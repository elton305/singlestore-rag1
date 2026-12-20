# SingleStore RAG App

A Retrieval-Augmented Generation (RAG) search app backed by **SingleStore**, **FastAPI**, and **384-dimensional embeddings** (`BAAI/bge-small-en-v1.5`, run locally with `sentence-transformers`), with a lightweight HTML frontend in `static/index.html`. It returns the best-matching passage from your documents; there is no LLM generation step and no paid API.

## Architecture

- `app.py` — SingleStore connection helper, embedding generation (`384` dims), and PDF ingestion into `document_chunks` (cleans the PDF text, splits it into sentence-aware chunks, embeds each chunk).
- `api.py` — FastAPI app serving `static/index.html` at `/` and hybrid vector + keyword search at `/ask` (`DOT_PRODUCT` with `JSON_ARRAY_PACK`, optional `category` filter, keyword re-ranking, single best result, and `extract_relevant_snippet` to return a readable 3-sentence snippet).
- `score_check.py` — prints raw similarity scores for test questions, for tuning `MIN_SCORE`.
- `static/index.html` — Search UI for querying ingested documents.

## Setup

1. Install dependencies:
   ```powershell
   pip install fastapi uvicorn singlestoredb pypdf python-dotenv sentence-transformers
   ```
   The embedding model is downloaded from Hugging Face on first use.

2. Create `.env` from the template and fill in your SingleStore Helios credentials (`SINGLESTORE_HOST`, `SINGLESTORE_PORT`, `SINGLESTORE_USER`, `SINGLESTORE_PASSWORD`, `SINGLESTORE_DB`):
   ```powershell
   copy .env.example .env
   ```

3. Create the tables in your database:
   ```sql
   CREATE TABLE documents (
     doc_id     VARCHAR(64)  NOT NULL PRIMARY KEY,
     title      VARCHAR(255) NOT NULL,
     category   VARCHAR(100),
     created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
   );

   CREATE TABLE document_chunks (
     id          BIGINT NOT NULL AUTO_INCREMENT PRIMARY KEY,
     doc_id      VARCHAR(64) NOT NULL,
     chunk_index INT NOT NULL,
     content     TEXT NOT NULL,
     embedding   VECTOR(384, F32) NOT NULL,
     KEY (doc_id) USING HASH
   );
   ```

4. Register the document. `ingest_pdf` only writes to `document_chunks`, and `/ask` joins on `documents`, so each document needs a row here or it will never appear in search results:
   ```sql
   INSERT INTO documents (doc_id, title, category) VALUES ('doc_001', 'RAG.pdf', 'rag');
   ```

5. Put the PDF in the project folder as `RAG.pdf` (it is not included in the repo) and ingest it. `python app.py` loads `RAG.pdf` as `doc_001`, replacing any existing chunks for that `doc_id`:
   ```powershell
   python app.py
   ```
   For another PDF, call `ingest_pdf("path.pdf", doc_id="doc_002")` from Python after adding its `documents` row.

6. Start the API:
   ```powershell
   uvicorn api:app --reload
   ```

7. Open `http://127.0.0.1:8000`.

## Notes & Trade-offs

- **Ingestion cleanup (`app.py`):** repeated page headers/footers, misplaced section headings, figure captions and the trailing reference list are removed before chunking. Chunks are sentence-aware (~800 chars, never split mid-word). Re-run `python app.py` after changing ingestion code.
- **Search (`api.py` `/ask`):** fetches the top 10 vector matches, keeps those scoring >= `MIN_SCORE` (0.65) or containing every query keyword (score >= 0.45), then re-ranks by keyword coverage and, for "what is X" questions, a sentence that defines X. The snippet starts at that definition or at the 3-sentence run covering the most query words, with bracketed citations like `[1]` removed.
- **Tuning:** `python score_check.py "question"` prints raw scores. All matching is local; no paid API is used.
- **Limits:** answers are passages copied from the document, so a topic the document only mentions briefly gets a brief answer.
