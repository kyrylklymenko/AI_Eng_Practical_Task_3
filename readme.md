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
- `src/graph/` is the LangGraph orchestration that joins all of the above into
  one pipeline (see *Orchestrated Pipeline* below).
- `src/db.py` pools PostgreSQL connections for every component.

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

`python -m src.db` drops and recreates every table. A database created by an
earlier revision only needs the additive migrations instead, which keep existing
reservations and are safe to re-run:

```powershell
python -m src.migrate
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

## Orchestrated Pipeline

`src/graph/` wires the RAG chatbot, the administrator agent and the MCP writer
into a single LangGraph state machine. One graph run handles one turn of one
conversation; a conversation is identified by a `thread_id`.

### Graph structure

```mermaid
graph TD;
    start[start] --> understand;
    understand -. question .-> answer_question;
    understand -. smalltalk .-> smalltalk;
    understand -. reservation .-> collect_details;
    collect_details -. incomplete .-> finish[end];
    collect_details -. complete .-> hold_slot;
    hold_slot -. rejected .-> finish;
    hold_slot -. held .-> request_approval;
    request_approval --> apply_decision;
    apply_decision -. approved .-> record_reservation;
    apply_decision -. refused .-> notify_customer;
    apply_decision -. failed .-> finish;
    record_reservation --> notify_customer;
    answer_question --> finish;
    smalltalk --> finish;
    notify_customer --> finish;
```

| Node | Responsibility |
| --- | --- |
| `understand` | One structured-output LLM call returns the intent *and* any reservation slots in the turn, so routing and slot filling never disagree. |
| `answer_question` | The grounded RAG agent: embed, retrieve, answer from the retrieved chunks only. |
| `smalltalk` | Keeps off-topic turns inside the assistant's stated scope. |
| `collect_details` | Asks for the slots still missing; the state reducer accumulates them across turns. |
| `hold_slot` | Creates the `PENDING` reservation and holds the exact availability row. |
| `request_approval` | Calls `interrupt(...)`, which checkpoints the thread and pauses the run until a human answers. |
| `apply_decision` | Hands the explicit human verdict to the LangChain administrator agent, which applies it through the approval tools. |
| `record_reservation` | Writes the confirmed record through the MCP server, as an MCP client over stdio. |
| `notify_customer` | Reports the outcome and clears the draft for the next booking. |

### Why the pieces are shaped this way

- **State reducers.** `messages` uses LangGraph's `add_messages`, and `draft`
  uses a custom `merge_draft` reducer so a turn that mentions only a car number
  does not erase the date gathered two turns earlier.
- **`interrupt` instead of polling.** The approval pause is the graph's own
  primitive: it persists the checkpoint, raises out of the run, and resumes at
  the same node when the caller passes `Command(resume=payload)`. The resume
  payload becomes the return value of `interrupt(...)`.
- **A checkpointer is mandatory.** Pausing means persisting. The default is
  SQLite (`GRAPH_CHECKPOINT_DB`), so a paused conversation survives an API
  restart. Tests use `InMemorySaver`.
- **One recording path.** The graph owns the recording step, so the
  `ApprovalService` it uses is built *without* an exporter. The older
  `/admin/approvals/...` endpoint keeps its exporter, and neither path writes
  the file twice.
- **Dependency injection.** Every collaborator arrives through
  `BookingGraphDependencies`, so the same compiled graph runs against real
  infrastructure or against fakes with no branching inside the nodes.

### Try it interactively

```powershell
python -m src.graph
```

The prompt switches to the administrator when the graph pauses for approval.

### Pipeline API

```powershell
curl -X POST http://127.0.0.1:8000/conversations/demo-1/messages `
	-H "Content-Type: application/json" `
	-d '{"message":"Where can I park?"}'
```

The same thread then takes a booking request. When a reply comes back with
`"status":"awaiting_approval"`, the administrator lists and resolves it:

```powershell
curl http://127.0.0.1:8000/admin/graph/pending
curl -X POST http://127.0.0.1:8000/admin/graph/approvals/1/decision `
	-H "Content-Type: application/json" `
	-d '{"decision":"approve","note":"Approved for the workshop."}'
```

`GET /conversations/{thread_id}` reports the persisted state of a thread. The
`approval_threads` table joins an approval request to the paused thread that
owns it.

## Testing

| Command | Scope |
| --- | --- |
| `python -m pytest tests/test_api.py tests/test_graph.py tests/test_file_io.py` | No external services. Graph routing, state reducers, the interrupt and resume cycle, and failure handling, all with fakes. |
| `python -m pytest -m integration` | Real PostgreSQL, real StructuredTools, a real MCP server subprocess. Skips itself when the database is unreachable. |
| `$env:RUN_LIVE_TESTS=1; python -m pytest -m live` | Adds the real OpenRouter models. Costs tokens, so it is opt-in. |

### Load tests

```powershell
python scripts/load_test.py --scenario all --stack fake --requests 60 --concurrency 12
python scripts/load_test.py --scenario all --stack db --requests 40 --concurrency 8
```

Scenarios are `chat` (interactive dialogue), `approval` (administrator
confirmations), `mcp` (record writing) and `pipeline` (the whole flow). Stacks
are `fake` (orchestration only), `db` (real PostgreSQL and MCP server) and
`live` (also the real models). Each scenario gets its own slot pool and its own
stack, so no scenario can consume another scenario's availability.

Measured on the development machine at `n=40, c=8` against the real database
and a real MCP server:

| Scenario | Throughput | p50 | p95 |
| --- | --- | --- | --- |
| `chat` | 60.9 req/s | 123 ms | 141 ms |
| `approval` | 12.7 req/s | 556 ms | 866 ms |
| `mcp` | 34.5 req/s | 204 ms | 256 ms |
| `pipeline` | 7.5 req/s | 964 ms | 1376 ms |

Two bottlenecks the load tests found, and what fixed them:

- **MCP cold start.** Spawning the server and completing the MCP handshake cost
  about 11.6 s, and lazily it landed on the first customer to be approved: p95
  was 8.2 s. The session is now warmed at start-up, and a steady-state write
  costs about 23 ms (against about 7 ms in-process, the difference being the
  stdio round trip). That moved the `mcp` scenario from 3.5 to 57 req/s.
- **Connection churn.** Opening a PostgreSQL connection cost about 324 ms and
  the approval path opened roughly seven of them. `src/db.py` now pools
  connections. Note that psycopg2 keeps only `minconn` idle connections and
  *closes* every connection returned beyond that, so `DB_POOL_MIN` must be at or
  above the worker count; at `minconn=1` the pool silently reconnected and more
  concurrency made throughput worse. With the pool tuned, `approval` went from
  1.2 to 12.7 req/s and `pipeline` from 0.8 to 7.5 req/s.

The writer serialises records behind one MCP session deliberately: a single
writer is what guarantees that concurrent approvals produce intact, separate
lines. The load test asserts that every record written under concurrency is
present and well formed.
