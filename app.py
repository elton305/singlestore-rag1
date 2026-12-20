import os
import re
from collections import Counter
from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader
import singlestoredb as s2
from sentence_transformers import SentenceTransformer

load_dotenv()


def get_connection():
    return s2.connect(
        host=os.environ["SINGLESTORE_HOST"],
        port=int(os.environ.get("SINGLESTORE_PORT", "3306")),
        user=os.environ["SINGLESTORE_USER"],
        password=os.environ["SINGLESTORE_PASSWORD"],
        database=os.environ["SINGLESTORE_DB"],
    )


def _strip_repeated_page_lines(pages: list[str], edge: int = 3) -> list[str]:
    """Remove running headers/footers: lines near the top or bottom of a page
    that repeat on at least half the pages once digits are ignored, e.g.
    '12/19/26, 11:46 PM Retrieval-augmented generation - Wikipedia' and
    'https://en.wikipedia.org/wiki/... 5/8' from browser-printed PDFs."""
    def key(line: str) -> str:
        return re.sub(r"\d+", "#", line.strip())

    page_lines = [p.splitlines() for p in pages]
    counts: Counter[str] = Counter()
    for lines in page_lines:
        edges = lines[:edge] + lines[-edge:]
        counts.update({key(l) for l in edges if l.strip()})

    threshold = max(2, (len(pages) + 1) // 2)
    repeated = {k for k, n in counts.items() if n >= threshold}

    cleaned = []
    for lines in page_lines:
        last = len(lines)
        kept = [
            l for i, l in enumerate(lines)
            if not ((i < edge or i >= last - edge) and key(l) in repeated)
        ]
        cleaned.append("\n".join(kept))
    return cleaned


def _is_heading(line: str) -> bool:
    line = line.strip()
    return (
        0 < len(line.split()) <= 5
        and line[0].isupper()
        and not re.search(r"[.!?,;:)\]\"]$", line)
        and "http" not in line
    )


def _drop_trailing_headings(pages: list[str]) -> list[str]:
    """pypdf puts a page's section headings ('Hybrid search', 'Challenges',
    'RAG poisoning') at the very end of the page, where they land in the
    middle of whatever sentence continues on the next page. Drop them."""
    cleaned = []
    for page in pages:
        lines = page.splitlines()
        while lines and _is_heading(lines[-1]):
            lines.pop()
        cleaned.append("\n".join(lines))
    return cleaned


def _drop_leading_captions(pages: list[str]) -> list[str]:
    """Figure captions sit in a narrow column, so pypdf returns them as a run
    of short lines at the top of the page, spliced into the running text.
    Drop that run when it starts with a capitalised line."""
    cleaned = []
    for page in pages:
        lines = page.splitlines()
        lengths = sorted(len(l) for l in lines if l.strip())
        if len(lengths) < 5:
            cleaned.append(page)
            continue
        short = 0.75 * lengths[len(lengths) // 2]
        n = 0
        while n < len(lines) and len(lines[n].strip()) < short:
            n += 1
        if n and lines[0].strip()[:1].isupper() and n < len(lines):
            lines = lines[n:]
        cleaned.append("\n".join(lines))
    return cleaned


def _cut_reference_list(text: str) -> str:
    """Drop a trailing numbered reference list ('1. "What is ..." (https://...).
    Retrieved ...'), so citations never come back as answers."""
    for m in re.finditer(r"^1\. ", text, flags=re.MULTILINE):
        tail = text[m.start():]
        if (
            re.search(r"^2\. ", tail, flags=re.MULTILINE)
            and re.search(r"^3\. ", tail, flags=re.MULTILINE)
            and len(re.findall(r"Retrieved|doi:|arXiv:|https?://", tail)) >= 5
        ):
            return text[: m.start()]
    return text


def extract_document_chunks(pdf_path: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    reader = PdfReader(pdf_path)
    pages = _strip_repeated_page_lines([page.extract_text() or "" for page in reader.pages])
    pages = _drop_leading_captions(_drop_trailing_headings(pages))
    full_text = re.sub(r"\s+", " ", _cut_reference_list("\n".join(pages))).strip()
    if not full_text:
        return []

    # Sentence-aware chunking: chunks always start and end on a sentence
    # boundary (never mid-word), and the last sentence(s) of each chunk, up to
    # `overlap` characters, are repeated at the start of the next one.
    sentences = re.split(r"(?<=[.!?])(?:\[\d+\])*\s+(?=[A-Z0-9\"(])", full_text)

    document_chunks: list[str] = []
    current: list[str] = []
    carry: list[str] = []
    for sentence in sentences:
        if current and len(" ".join(current + [sentence])) > chunk_size:
            document_chunks.append(" ".join(current))
            carry = []
            for s in reversed(current):
                if len(" ".join([s] + carry)) > overlap:
                    break
                carry.insert(0, s)
            current = list(carry)
        current.append(sentence)
    if current:
        tail = " ".join(current)
        new_part = " ".join(current[len(carry):]) if document_chunks else tail
        # A short leftover tail is merged into the previous chunk instead of
        # standing alone without context.
        if document_chunks and new_part and len(tail) < chunk_size // 4:
            document_chunks[-1] += " " + new_part
        elif new_part:
            document_chunks.append(tail)
    return document_chunks


_MODEL_NAME = "BAAI/bge-small-en-v1.5"  # 384 dimensions
_model: SentenceTransformer | None = None


def get_embedding_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(_MODEL_NAME)
    return _model


def embed_text(text: str, dims: int = 384) -> list[float]:
    vec = get_embedding_model().encode(text, normalize_embeddings=True).tolist()
    return vec[:dims]


def ingest_pdf(pdf_path: str, doc_id: str, category: str = "general") -> int:
    path = Path(pdf_path)
    document_chunks = extract_document_chunks(str(path))
    if not document_chunks:
        return 0

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM document_chunks WHERE doc_id = %s",
                (doc_id,),
            )
            for idx, chunk in enumerate(document_chunks):
                vec_json = str(embed_text(chunk, dims=384))
                cur.execute(
                    """
                    INSERT INTO document_chunks (doc_id, chunk_index, content, embedding)
                    VALUES (%s, %s, %s, JSON_ARRAY_PACK(%s))
                    """,
                    (doc_id, idx, chunk, vec_json),
                )
        conn.commit()
        return len(document_chunks)
    finally:
        conn.close()


if __name__ == "__main__":
    sample_pdf = "RAG.pdf"
    if Path(sample_pdf).exists():
        count = ingest_pdf(sample_pdf, doc_id="doc_001", category="rag")
        print(f"Inserted {count} document_chunks for doc_001")
    else:
        print(f"Place a PDF at {sample_pdf} and re-run.")