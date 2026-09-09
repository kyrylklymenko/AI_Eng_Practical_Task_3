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
- `src/reservations.py` manages held reservation requests and approval decisions.
- `src/agents/approval_agent.py` is a LangChain administrator-facing agent.
- `src/mcp/file_io.py` is the local FastMCP confirmed-reservation file writer.

The database also contains tables for spaces, working hours, availability, and
reservations. `POST /reservations` accepts customer details and creates a
pending reservation request only when the requested exact availability slot is
open. The operation holds the slot while the administrator decides. Approval
confirms the hold; refusal releases the exact slot in the same transaction.
Dynamic availability lookup is not yet exposed as a separate endpoint.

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
`LOG_LEVEL`. `RESERVATIONS_OUTPUT_FILE` is optional and, when set, must point
inside `data/output`; it defaults to `data/output/confirmed_reservations.txt`.

Initialize the local database, then load the static-document embeddings:

```powershell
python -m src.db
python -m src.ingestion.embed_and_load --dry-run
python -m src.ingestion.embed_and_load
```

The final ingestion command requires both a configured OpenRouter key and a
reachable PostgreSQL database. The approval tables are part of the schema, so
reinitialize a local course database created before this feature was added.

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

### Submit A Reservation Request

Reservations must match an existing available slot. The API checks the space
capacity, so `party_size` must not exceed the selected room's capacity. It
returns `409 Conflict` when a valid slot is already unavailable and `404` when
the named space does not exist.

```powershell
curl -X POST http://127.0.0.1:8000/reservations `
	-H "Content-Type: application/json" `
	-d '{"customer_name":"Avery Morgan","customer_contact":"avery@example.com","car_number":"AB123CD","space_name":"Studio A","date":"2026-08-12","start_time":"09:00:00","end_time":"11:00:00","party_size":6}'
```

The `202 Accepted` response includes `approval_request_id` and a `PENDING`
status, but never returns `customer_contact`.

### Administrator Approval Agent

This course demonstration uses a local API endpoint instead of an email or
messenger service. The second agent is a LangChain tool-calling agent that
inspects the pending request, then applies the explicit administrator decision.

Inspect a request:

```powershell
curl http://127.0.0.1:8000/admin/approvals/1
```

Approve it:

```powershell
curl -X POST http://127.0.0.1:8000/admin/approvals/1/decision `
	-H "Content-Type: application/json" `
	-d '{"decision":"approve","note":"Approved for the workshop."}'
```

To refuse instead, send `{"decision":"refuse"}`. A refusal releases the
held slot so it can be requested again. This endpoint is intentionally
unauthenticated and synchronous because it is a local course exercise, not a
production administrator channel.

### Confirmed Reservation Export

After an administrator approves a request, the local FastMCP file writer
appends one record to `data/output/confirmed_reservations.txt`. It writes only
approved reservations in this logical format:

```text
Name | Car Number | Reservation Period | Approval Time
```

The MCP tool accepts only these four structured values and always writes below
the project-owned `data/output` directory. It uses append-only UTF-8 output,
CSV escaping for pipe characters, and a forced file sync. Start it locally
over stdio for MCP-client demonstrations:

```powershell
python -m src.mcp.file_io
```

## Tests

The API tests use a dependency override and do not require PostgreSQL,
OpenRouter credentials, or loaded embeddings:

```powershell
python -m pytest tests/test_api.py
```
