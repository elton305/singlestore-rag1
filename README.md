Markdown
# SingleStore RAG App

A Retrieval-Augmented Generation (RAG) web app backed by **SingleStore**, **FastAPI**, and **384-dimensional embeddings** (`BAAI/bge-small-en-v1.5`), with a lightweight HTML frontend in `static/index.html`.

## Architecture

- `app.py` — SingleStore connection helper, embedding generation (`384` dims), and PDF ingestion into `documents` and `document_chunks`.
- `api.py` — FastAPI app serving `static/index.html` at `/` and hybrid vector + metadata search at `/ask` (`DOT_PRODUCT` with `JSON_ARRAY_PACK`, optional `category` filter, `LIMIT` / single-result focus, and `extract_relevant_snippet` to strip `[1]` citations and avoid mid-word cuts).
- `static/index.html` — Search UI for querying ingested documents.

## Setup

1. Install dependencies:
   ```powershell
   pip install fastapi uvicorn singlestoredb pypdf python-dotenv
   ```
   *(Add your embedding library here if it is not already in `app.py`.)*

2. Create `.env` from the template and fill in your SingleStore Helios credentials:
   ```powershell
   copy .env.example .env
   ```

3. Ensure the `documents` and `document_chunks` tables exist in your database (with `VECTOR(384)` embeddings on `document_chunks`).

4. Ingest a document (e.g., `RAG.pdf`) via `app.py`, then start the API:
   ```powershell
   uvicorn api:app --reload
   ```

5. Open `http://127.0.0.1:8000`.

## Notes & Trade-offs

- **Query-time snippet cleanup:** `extract_relevant_snippet` strips bracketed citations and drops trailing incomplete fragments on read so existing rows don't require an immediate re-embed.
- **Ingestion cleanup (`app.py`):** repeated page headers/footers, misplaced section headings, figure captions and the trailing reference list are removed before chunking. Chunks are sentence-aware (~800 chars, never split mid-word). Re-run `python app.py` after changing ingestion code.
- **Search (`api.py` `/ask`):** fetches the top 10 vector matches, keeps those scoring >= `MIN_SCORE` (0.65) or containing every query keyword (score >= 0.45), then re-ranks by keyword coverage and, for "what is X" questions, a sentence that defines X. The snippet starts at that definition or at the 3-sentence run covering the most query words.
- **Tuning:** `python score_check.py "question"` prints raw scores. All matching is local; no paid API is used.
