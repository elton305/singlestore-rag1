from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from app import embed_text, get_connection

app = FastAPI(title="SingleStore RAG API")
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/ask")
def ask(
    q: str = Query(..., min_length=1),
    category: str | None = None,
    top_k: int = Query(3, ge=1, le=20),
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

    return {
        "query": q,
        "category": category,
        "results": [
            {
                "doc_id": r[0],
                "title": r[1],
                "category": r[2],
                "chunk_index": r[3],
                "content": r[4],
                "score": r[5],
            }
            for r in rows
        ],
    }