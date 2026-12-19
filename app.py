import os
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


def extract_document_chunks(pdf_path: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    reader = PdfReader(pdf_path)
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    if not full_text:
        return []

    document_chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(full_text), step):
        piece = full_text[i : i + chunk_size].strip()
        if piece:
            document_chunks.append(piece)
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