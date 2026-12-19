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

    terms = {w.lower() for w in re.findall(r"[a-z0-9]{3,}", query)}
    if terms:
        ranked = sorted(
            enumerate(sentences),
            key=lambda item: (
                sum(1 for t in terms if t in item[1].lower()),
                -item[0],
            ),
            reverse=True,
        )
        picked = sorted(i for i, _ in ranked[:max_sentences])
        return " ".join(sentences[i] for i in picked).strip()

    return " ".join(sentences[:max_sentences]).strip()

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

    sql += " ORDER BY score DESC LIMIT %s"
    params.append(top_k)

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, tuple(params))
            rows = cur.fetchall()
    finally:
        conn.close()


    MIN_SCORE = 0.55  # tune after testing 2-3 unrelated queries
    filtered_rows = [r for r in rows if r[5] is not None and r[5] >= MIN_SCORE]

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