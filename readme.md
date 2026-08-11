# Harborview Studios Booking Assistant

This project is a grounded retrieval-augmented generation (RAG) chatbot for
Harborview Studios booking information. It retrieves relevant chunks from the
static Markdown documentation in `data/static_docs/` and asks an OpenRouter
chat model to answer using only those chunks. When the documentation does not
contain an answer, the assistant returns its explicit fallback response.

## Architecture

- FastAPI and Uvicorn expose the HTTP API.
- OpenRouter provides the OpenAI-compatible chat and embedding APIs.
- PostgreSQL with pgvector stores 1536-dimensional document embeddings.
- `src/chat/orchestrator.py` coordinates embedding, retrieval, and generation.
- `src/api/main.py` exposes a minimal public API with source citations.

The database also contains tables for spaces, working hours, availability, and
reservations. Those tables are seeded for future work but are not exposed by
the current API. This version is read-only documentation chat; it does not
create reservations or query dynamic availability.

## Setup

Create and activate a virtual environment, then install the project and test
dependencies:

```powershell
python -m pip install -e ".[test]"
```

Set the following environment variables, for example in a local `.env` file:

```text
DATABASE_URL=postgresql://user:password@localhost:5432/harborview
OPENROUTER_API_KEY=your-key
```

Optional settings are `OPENROUTER_BASE_URL`, `CHAT_MODEL`, `EMBEDDING_MODEL`,
`EMBEDDING_DIM` (must remain `1536`), `RETRIEVAL_TOP_K`, `APP_ENV`, and
`LOG_LEVEL`.

Initialize the local database, then load the static-document embeddings:

```powershell
python -m src.db
python -m src.ingestion.embed_and_load --dry-run
python -m src.ingestion.embed_and_load
```

The final ingestion command requires both a configured OpenRouter key and a
reachable PostgreSQL database.

## Run The API

```powershell
uvicorn src.api.main:app --reload
```

The interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

### Health

```powershell
curl http://127.0.0.1:8000/health
```

Expected response:

```json
{"status":"ok"}
```

### Chat

```powershell
curl -X POST http://127.0.0.1:8000/chat `
	-H "Content-Type: application/json" `
	-d '{"question":"What is the cancellation policy?"}'
```

The response contains `answer`, optional token `usage`, and citation metadata
(`source`, `heading`, and vector `distance`). Retrieved document contents are
not returned by the API.

## Tests

The API tests use a dependency override and do not require PostgreSQL,
OpenRouter credentials, or loaded embeddings:

```powershell
python -m pytest tests/test_api.py
```
