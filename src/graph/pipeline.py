"""Application-facing wrapper around the compiled booking graph.

The FastAPI layer, the command-line demonstration and the tests all drive the
pipeline through this class so that thread handling, interrupt detection and
result shaping exist in exactly one place.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from src.graph.builder import BookingGraphDependencies, build_booking_graph


@dataclass
class TurnResult:
    """What a caller needs to know after one graph run on a thread."""

    thread_id: str
    status: str
    answer: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] | None = None
    missing_fields: list[str] = field(default_factory=list)
    approval_request_id: int | None = None
    approval_status: str | None = None
    agent_message: str | None = None
    export_path: str | None = None
    export_warning: str | None = None
    interrupt: dict[str, Any] | None = None
    error: str | None = None


class BookingPipeline:
    """Drive one LangGraph thread per customer conversation."""

    def __init__(self, deps: BookingGraphDependencies, checkpointer=None) -> None:
        self.deps = deps
        self.graph = build_booking_graph(deps, checkpointer=checkpointer)

    # ---------------------------------------------------------------- run --- #

    def send(self, thread_id: str, text: str) -> TurnResult:
        """Run one customer turn through the graph."""
        normalized = text.strip()
        if not normalized:
            raise ValueError("Message must not be empty.")
        return self._run(
            thread_id,
            {"messages": [HumanMessage(content=normalized)], "thread_id": thread_id},
        )

    def decide(
        self,
        thread_id: str,
        decision: str,
        note: str | None = None,
        decided_by: str = "administrator",
    ) -> TurnResult:
        """Resume a thread that is paused at the administrator approval node."""
        verdict = decision.strip().lower()
        if verdict not in {"approve", "refuse"}:
            raise ValueError("Decision must be 'approve' or 'refuse'.")
        if self.pending_interrupt(thread_id) is None:
            raise LookupError(f"Thread {thread_id!r} is not awaiting an approval decision.")
        payload = {"decision": verdict, "note": note, "decided_by": decided_by}
        return self._run(thread_id, Command(resume=payload))

    def _run(self, thread_id: str, payload: Any) -> TurnResult:
        config = {"configurable": {"thread_id": thread_id}}
        state = self.graph.invoke(payload, config=config)
        return self._to_result(thread_id, state)

    # -------------------------------------------------------------- state --- #

    def snapshot(self, thread_id: str) -> dict[str, Any]:
        """Return the persisted state of a thread, empty when it is unknown."""
        return dict(
            self.graph.get_state({"configurable": {"thread_id": thread_id}}).values or {}
        )

    def pending_interrupt(self, thread_id: str) -> dict[str, Any] | None:
        """Return the pending approval payload when the thread is paused."""
        snapshot = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        for task in snapshot.tasks:
            for pending in getattr(task, "interrupts", ()) or ():
                value = getattr(pending, "value", None)
                if isinstance(value, dict):
                    return value
        return None

    # ------------------------------------------------------------ shaping --- #

    def _to_result(self, thread_id: str, state: dict[str, Any]) -> TurnResult:
        pending = _first_interrupt(state) or self.pending_interrupt(thread_id)
        answer = _last_ai_text(state)
        return TurnResult(
            thread_id=thread_id,
            status=_status(state, pending),
            answer=answer,
            citations=list(state.get("citations") or []),
            usage=state.get("usage"),
            missing_fields=list(state.get("missing_fields") or []),
            approval_request_id=state.get("approval_request_id"),
            approval_status=state.get("approval_status"),
            agent_message=state.get("agent_message"),
            export_path=state.get("export_path"),
            export_warning=state.get("export_warning"),
            interrupt=pending,
            error=state.get("error"),
        )


def _first_interrupt(state: dict[str, Any]) -> dict[str, Any] | None:
    """Read the interrupt that ``invoke`` reports when a run pauses."""
    for pending in state.get("__interrupt__") or ():
        value = getattr(pending, "value", pending)
        if isinstance(value, dict):
            return value
    return None


def _last_ai_text(state: dict[str, Any]) -> str:
    for message in reversed(state.get("messages") or []):
        if getattr(message, "type", None) == "ai":
            return str(message.content)
    return ""


def _status(state: dict[str, Any], pending: dict[str, Any] | None) -> str:
    if pending is not None:
        return "awaiting_approval"
    stage = state.get("stage")
    if stage in {"answered", "needs_details", "slot_rejected", "failed"}:
        return stage
    if state.get("approval_status") == "APPROVED":
        return "approved"
    if state.get("approval_status") == "REFUSED":
        return "refused"
    return "answered"
