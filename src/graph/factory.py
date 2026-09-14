"""Construction of the production booking pipeline from application settings."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from src.agents.approval_agent import ApprovalAgent
from src.chat.orchestrator import ChatOrchestrator
from src.config import Settings
from src.embeddings import EmbeddingService
from src.graph.builder import BookingGraphDependencies
from src.graph.mcp_writer import build_reservation_writer
from src.graph.pipeline import BookingPipeline
from src.graph.registry import ApprovalThreadRegistry
from src.graph.understanding import LLMUnderstander
from src.reservations import ApprovalService, ReservationService
from src.retrieval.vector_store import VectorStore


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_checkpointer(settings: Settings):
    """Create the durable checkpointer that makes approval interrupts survivable.

    SQLite is used instead of the in-memory saver so a paused conversation is
    still resumable after the API process restarts. ``check_same_thread=False``
    is required because FastAPI serves synchronous endpoints from a thread pool.
    """
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.checkpoint.sqlite import SqliteSaver

    target = settings.graph_checkpoint_db
    if target in {"", ":memory:"}:
        return InMemorySaver()

    path = Path(target)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), check_same_thread=False)
    saver = SqliteSaver(connection)
    saver.setup()
    return saver


def build_pipeline(settings: Settings | None = None) -> BookingPipeline:
    """Wire every real component into one compiled, checkpointed pipeline."""
    active = settings or Settings.from_env()
    llm_client = active.create_llm_client()

    orchestrator = ChatOrchestrator(
        embedding_service=EmbeddingService(
            client=llm_client, model=active.embedding_model
        ),
        vector_store=VectorStore(database_url=active.database_url),
        client=llm_client,
        chat_model=active.chat_model,
        retrieval_top_k=active.retrieval_top_k,
    )

    # The graph owns the recording step, so this approval service deliberately
    # has no exporter: approving must not write the file twice.
    approval_service = ApprovalService()
    registry = ApprovalThreadRegistry()
    registry.ensure_table()

    writer = build_reservation_writer(
        active.reservation_writer_mode, active.reservations_output_file
    )
    # Pay the MCP server's start-up cost now, not on the first approval.
    if hasattr(writer, "warmup"):
        writer.warmup()

    deps = BookingGraphDependencies(
        understander=LLMUnderstander.from_settings(active),
        orchestrator=orchestrator,
        reservation_service=ReservationService(),
        approval_service=approval_service,
        approval_agent=ApprovalAgent.from_settings(active, approval_service),
        reservation_writer=writer,
        thread_registry=registry,
    )
    return BookingPipeline(deps, checkpointer=build_checkpointer(active))
