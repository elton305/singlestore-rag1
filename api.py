from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from app import embed_text, get_connection
import re


def clean_text(text: str) -> str:
    # Remove citation brackets like [1], [1][2]
    text = re.sub(r"\[\d+\]", "", text)
    # Remove repeated adjacent title prefixes like "RAG RAG is..."
    text = re.sub(r"\b(.{15,80}?)\s+\1\b", r"\1", text, flags=re.IGNORECASE)
    # Collapse newlines/extra spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_relevant_snippet(chunk: str, query: str, max_sentences: int = 3) -> str:
    text = clean_text(chunk)
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"])", text)

    # Drop a trailing cut-off fragment that has no sentence-ending punctuation
    if sentences and not re.search(r"[.!?][\"')\]]?$", sentences[-1]):
        sentences = sentences[:-1]

    if not sentences:
        return text

    # Pick the run of consecutive sentences that covers the most query words,
    # so the snippet reads as one passage instead of stitched-together lines.
    terms = query_keywords(query, min_len=3)
    def hits(text: str) -> int:
        text = text.lower()
        return sum(1 for t in terms if re.search(r"\b" + re.escape(t), text))

    # For "what is X" questions, start at the sentence that defines X.
    for i, s in enumerate(sentences):
        if is_definition(s, query):
            return " ".join(sentences[i : i + max_sentences]).strip()

    # Otherwise rank by query words covered, then prefer windows that open on
    # a sentence mentioning the topic, then the earliest window.
    best_start, best_rank = 0, (-1, -1)
    for start in range(max(1, len(sentences) - max_sentences + 1)):
        rank = (
            hits(" ".join(sentences[start : start + max_sentences])),
            1 if hits(sentences[start]) else 0,
        )
        if rank > best_rank:
            best_start, best_rank = start, rank
    return " ".join(sentences[best_start : best_start + max_sentences]).strip()

STOPWORDS = {
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "does", "did", "do", "is", "are", "was", "were", "the", "and", "for",
    "with", "about", "from", "into", "that", "this", "these", "those",
    "there", "their", "they", "have", "has", "can", "could", "would",
    "should", "will", "explain", "tell", "describe", "define", "mean",
    "means", "meaning", "please", "give", "some", "any", "work", "works",
}
KEYWORD_MIN_SCORE = 0.45  # keyword fallback still needs some semantic similarity
CANDIDATES = 10  # vector matches fetched before keyword re-ranking
KEYWORD_BOOST = 0.1  # added to the score when every query word is in the chunk


def query_keywords(query: str, min_len: int = 4) -> set[str]:
    words = re.findall(r"[a-z0-9]+", query.lower())
    return {w for w in words if len(w) >= min_len and w not in STOPWORDS}


DEFINITION_QUESTION = re.compile(r"^\s*(what\s+(is|are|was|were)|define|meaning\s+of)\b", re.I)
DEFINITION_BOOST = 0.1  # added to chunks that contain a definition of the topic


def is_definition(sentence: str, query: str) -> bool:
    """True for sentences like 'Text chunking divides documents...' or
    'Retrieval-augmented generation (RAG) is a technique...' that define a
    word from a 'what is X' question. Every topic word must appear in the
    sentence's subject (before the verb), so 'LLMs with RAG are programmed'
    does not count as defining 'the limitations of RAG'."""
    if not DEFINITION_QUESTION.match(query):
        return False
    terms = query_keywords(query, min_len=3)
    if not terms:
        return False
    verb = re.search(
        r"\)?\s+(is|are|refers to|means|describes|divides|involves)\b", sentence, re.I
    )
    if not verb or verb.start() > 80:
        return False
    subject = sentence[: verb.start()].lower()
    return all(re.search(r"\b" + re.escape(t), subject) for t in terms)


def has_definition(chunk: str, query: str) -> bool:
    return any(is_definition(s, query) for s in re.split(r"(?<=[.!?])\s+", chunk))


def keyword_coverage(chunk: str, query: str) -> float:
    terms = query_keywords(query, min_len=3)
    if not terms:
        return 0.0
    text = chunk.lower()
    return sum(1 for t in terms if re.search(r"\b" + re.escape(t), text)) / len(terms)


def keyword_match(chunk: str, query: str, score: float) -> bool:
    # Short questions ("What is poisoning?") embed weakly and score below
    # MIN_SCORE even when the top chunk is right. Accept them when every
    # meaningful query word appears in the chunk (prefix match, so
    # "poison" also matches "poisoning").
    if score < KEYWORD_MIN_SCORE:
        return False
    keywords = query_keywords(query)
    if not keywords:
        return False
    text = chunk.lower()
    return all(re.search(r"\b" + re.escape(k), text) for k in keywords)


app = FastAPI(title="SingleStore RAG API")
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/ask")
def ask(
    q: str = Query(..., min_length=1),
    category: str | None = None,
    top_k: int = Query(1, ge=1, le=1),
):
    vec_json = str(embed_text(q, dims=384))

    sql = """
        SELECT
            c.doc_id,
            d.title,
            d.category,
            c.chunk_index,
            c.content,
            DOT_PRODUCT(c.embedding, JSON_ARRAY_PACK(%s)) AS score
        FROM document_chunks c
        JOIN documents d ON d.doc_id = c.doc_id
        WHERE 1=1
    """
    params: list = [vec_json]

    if category:
        sql += " AND d.category = %s"
        params.append(category)

    # Fetch several vector matches, then re-rank them with keyword overlap
    # below (hybrid search) before keeping the best top_k.
    sql += " ORDER BY score DESC LIMIT %s"
    params.append(CANDIDATES)

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, tuple(params))
            rows = cur.fetchall()
    finally:
        conn.close()


    MIN_SCORE = 0.65  # related queries scored >=0.72, unrelated <=0.58 (see score_check.py)
    filtered_rows = [
        r for r in rows
        if r[5] is not None and (r[5] >= MIN_SCORE or keyword_match(r[4], q, r[5]))
    ]
    filtered_rows.sort(
        key=lambda r: r[5]
        + KEYWORD_BOOST * keyword_coverage(r[4], q)
        + (DEFINITION_BOOST if has_definition(r[4], q) else 0),
        reverse=True,
    )
    filtered_rows = filtered_rows[:top_k]

    if not filtered_rows:
        return {
            "query": q,
            "category": category,
            "results": [],
            "message": "No relevant match found in the indexed documents.",
        }

    return {
        "query": q,
        "category": category,
        "results": [
            {
                "doc_id": r[0],
                "title": r[1],
                "category": r[2],
                "chunk_index": r[3],
                "content": extract_relevant_snippet(r[4], q, max_sentences=3),
                "score": r[5],
            }
            for r in filtered_rows
        ],
    }