"""Print raw top scores for related and unrelated queries, to tune MIN_SCORE in api.py."""
import sys

from app import embed_text, get_connection

QUERIES = sys.argv[1:] or [
    # related to RAG.pdf
    "What is retrieval augmented generation?",
    "How does the retriever find relevant documents?",
    # unrelated
    "best pizza recipe",
    "weather in Paris tomorrow",
    "who won the football world cup",
]

SQL = """
    SELECT d.title, c.chunk_index,
           DOT_PRODUCT(c.embedding, JSON_ARRAY_PACK(%s)) AS score
    FROM document_chunks c
    JOIN documents d ON d.doc_id = c.doc_id
    ORDER BY score DESC LIMIT 3
"""

conn = get_connection()
try:
    with conn.cursor() as cur:
        for q in QUERIES:
            cur.execute(SQL, (str(embed_text(q, dims=384)),))
            rows = cur.fetchall()
            print(f"\n{q}")
            for title, idx, score in rows:
                print(f"  {score:.4f}  {title} #{idx}")
finally:
    conn.close()
