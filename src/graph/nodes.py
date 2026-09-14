"""Node implementations for the booking pipeline graph.

Every node is a plain function of ``(state, dependencies) -> partial state``.
They are bound to the graph in ``src/graph/builder.py``; keeping them free of
graph machinery makes each stage directly unit-testable.
"""

from __future__ import annotations

from datetime import date as date_type, datetime, time as time_type
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.types import interrupt

from src.graph.state import (
    FIELD_PROMPTS,
    REQUIRED_DRAFT_FIELDS,
    BookingState,
    ReservationDraft,
)
from src.mcp.file_io import ReservationExportError
from src.reservations import ReservationError, ReservationRequest


FALLBACK_SMALLTALK = (
    "I can answer questions about Harborview Studios and take reservation "
    "requests. What would you like to do?"
)


# --------------------------------------------------------------------------- #
# 1. User interaction (chatbot + RAG)
# --------------------------------------------------------------------------- #


def understand(state: BookingState, deps) -> dict[str, Any]:
    """Classify the turn and harvest any reservation slots the user mentioned."""
    result = deps.understander.understand(state.get("messages"))
    return {"intent": result.intent, "draft": result.to_draft()}


def answer_question(state: BookingState, deps) -> dict[str, Any]:
    """Answer from the retrieved static documentation only (the RAG agent)."""
    question = _last_user_text(state)
    response = deps.orchestrator.answer(question)
    citations = [
        {
            "source": str(chunk.get("source", "")),
            "heading": _heading(chunk.get("metadata")),
            "distance": float(chunk.get("distance", 0.0)),
        }
        for chunk in response.chunks
    ]
    return {
        "messages": [AIMessage(content=response.answer)],
        "citations": citations,
        "usage": _usage(response.usage),
        "stage": "answered",
    }


def smalltalk(state: BookingState, deps) -> dict[str, Any]:
    """Keep off-topic turns inside the assistant's stated scope."""
    return {
        "messages": [AIMessage(content=FALLBACK_SMALLTALK)],
        "citations": [],
        "stage": "answered",
    }


# --------------------------------------------------------------------------- #
# 2. Slot filling and slot holding
# --------------------------------------------------------------------------- #


def collect_details(state: BookingState, deps) -> dict[str, Any]:
    """Ask for whatever the reservation still needs, or pass it downstream."""
    draft: ReservationDraft = state.get("draft") or {}
    missing = [field for field in REQUIRED_DRAFT_FIELDS if not draft.get(field)]
    if not missing:
        return {"missing_fields": [], "citations": []}

    wanted = ", ".join(FIELD_PROMPTS[field] for field in missing)
    return {
        "missing_fields": missing,
        "citations": [],
        "messages": [
            AIMessage(
                content=f"To submit the reservation request I still need {wanted}."
            )
        ],
        "stage": "needs_details",
    }


def hold_slot(state: BookingState, deps) -> dict[str, Any]:
    """Create the PENDING reservation and hold the exact availability slot."""
    draft: ReservationDraft = state.get("draft") or {}
    try:
        request = _to_reservation_request(draft)
    except ValueError as error:
        return _slot_rejected(str(error), clear=_invalid_fields(error))

    try:
        reservation = deps.reservation_service.create(request)
    except ReservationError as error:
        return _slot_rejected(
            str(error), clear=["date", "start_time", "end_time", "space_name"]
        )
    except Exception as error:  # noqa: BLE001 - the customer must not see internals
        return {
            "messages": [
                AIMessage(
                    content="The booking system is unavailable right now. Please try again."
                )
            ],
            "stage": "failed",
            "error": f"{type(error).__name__}: {error}",
        }

    thread_id = state.get("thread_id") or ""
    if deps.thread_registry is not None and thread_id:
        deps.thread_registry.link(reservation.approval_request_id, thread_id)

    return {
        "reservation_id": reservation.id,
        "approval_request_id": reservation.approval_request_id,
        "approval_status": reservation.approval_status,
        "missing_fields": [],
        "messages": [
            AIMessage(
                content=(
                    f"Thanks. Request #{reservation.approval_request_id} for "
                    f"{reservation.space_name} on {reservation.date.isoformat()} "
                    f"{reservation.start_time.isoformat(timespec='minutes')}-"
                    f"{reservation.end_time.isoformat(timespec='minutes')} is on hold "
                    "and waiting for administrator approval."
                )
            )
        ],
    }


# --------------------------------------------------------------------------- #
# 3. Human-in-the-loop administrator approval
# --------------------------------------------------------------------------- #


def request_approval(state: BookingState, deps) -> dict[str, Any]:
    """Pause the graph until a human administrator supplies a decision.

    ``interrupt`` persists the checkpoint and raises out of the run. The graph
    resumes at this exact node when the caller invokes it again with
    ``Command(resume=...)``, and the resume payload becomes the return value.
    """
    approval = deps.approval_service.get(state["approval_request_id"])
    decision = interrupt(
        {
            "type": "reservation_approval",
            "thread_id": state.get("thread_id"),
            "approval_request_id": approval.id,
            "reservation_id": approval.reservation_id,
            "customer_name": approval.customer_name,
            "car_number": approval.car_number,
            "space_name": approval.space_name,
            "date": approval.date.isoformat(),
            "start_time": approval.start_time.isoformat(timespec="minutes"),
            "end_time": approval.end_time.isoformat(timespec="minutes"),
            "party_size": approval.party_size,
            "hourly_rate": float(approval.hourly_rate),
            "question": "Approve or refuse this reservation request?",
        }
    )
    return {"decision": _normalize_decision(decision), "stage": "awaiting_approval"}


def apply_decision(state: BookingState, deps) -> dict[str, Any]:
    """Hand the explicit human decision to the administrator agent."""
    decision = state.get("decision") or {}
    approval_request_id = state["approval_request_id"]
    verdict = decision.get("decision", "refuse")
    note = decision.get("note")
    try:
        agent_message = deps.approval_agent.decide(approval_request_id, verdict, note)
        approval = deps.approval_service.get(approval_request_id)
    except Exception as error:  # noqa: BLE001 - keep the pipeline observable
        return {
            "stage": "failed",
            "error": f"{type(error).__name__}: {error}",
            "messages": [
                AIMessage(
                    content="The approval step failed. An administrator will follow up."
                )
            ],
        }

    return {
        "approval_status": approval.status,
        "agent_message": agent_message,
        "stage": "approved" if approval.status == "APPROVED" else "refused",
    }


# --------------------------------------------------------------------------- #
# 4. Data recording through the MCP server
# --------------------------------------------------------------------------- #


def record_reservation(state: BookingState, deps) -> dict[str, Any]:
    """Write the confirmed reservation through the MCP file-writer tool."""
    approval = deps.approval_service.get(state["approval_request_id"])
    if approval.status != "APPROVED" or approval.decided_at is None:
        return {"export_warning": "Only approved reservations are recorded."}

    reservation_period = (
        f"{approval.date.isoformat()} "
        f"{approval.start_time.isoformat(timespec='minutes')}-"
        f"{approval.end_time.isoformat(timespec='minutes')}"
    )
    try:
        receipt = deps.reservation_writer.write(
            customer_name=approval.customer_name,
            car_number=approval.car_number,
            reservation_period=reservation_period,
            approval_time=approval.decided_at.isoformat(sep=" ", timespec="seconds"),
        )
    except Exception as error:  # noqa: BLE001 - approval must survive an export fault
        return {
            "export_warning": "Reservation approved, but the MCP export failed.",
            "error": f"{type(error).__name__}: {error}",
        }
    return {"export_path": receipt, "export_warning": None}


def notify_customer(state: BookingState, deps) -> dict[str, Any]:
    """Close the loop with the customer and reset the draft for the next booking."""
    status = state.get("approval_status")
    decision = state.get("decision") or {}
    note = decision.get("note")
    approval_request_id = state.get("approval_request_id")

    if status == "APPROVED":
        text = (
            f"Your reservation request #{approval_request_id} was approved and recorded."
        )
        if state.get("export_warning"):
            text += " The confirmation file could not be updated; staff were notified."
    elif status == "REFUSED":
        text = (
            f"Your reservation request #{approval_request_id} was refused and the slot "
            "was released."
        )
    else:
        text = f"Reservation request #{approval_request_id} could not be completed."
    if note:
        text += f" Administrator note: {note}"

    return {"messages": [AIMessage(content=text)], "draft": {}, "decision": None}


# --------------------------------------------------------------------------- #
# Routing helpers
# --------------------------------------------------------------------------- #


def route_intent(state: BookingState) -> str:
    intent = state.get("intent", "smalltalk")
    if intent == "reservation":
        return "collect_details"
    if intent == "question":
        return "answer_question"
    return "smalltalk"


def route_after_collect(state: BookingState) -> str:
    return "hold_slot" if not state.get("missing_fields") else "end"


def route_after_hold(state: BookingState) -> str:
    return "request_approval" if state.get("approval_request_id") else "end"


def route_after_decision(state: BookingState) -> str:
    if state.get("stage") == "failed":
        # The decision node already told the customer; do not overwrite that.
        return "end"
    if state.get("approval_status") == "APPROVED":
        return "record_reservation"
    return "notify_customer"


# --------------------------------------------------------------------------- #
# Private helpers
# --------------------------------------------------------------------------- #


def _last_user_text(state: BookingState) -> str:
    for message in reversed(state.get("messages", [])):
        if message.type == "human":
            return str(message.content)
    raise ValueError("The conversation contains no user message.")


def _heading(metadata: Any) -> str | None:
    if isinstance(metadata, dict):
        heading = metadata.get("heading")
        if isinstance(heading, str) and heading:
            return heading
    return None


def _usage(usage: Any) -> dict[str, int] | None:
    if usage is None:
        return None
    return {
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
    }


class _DraftFieldError(ValueError):
    """A slot value the customer must restate before the request can proceed."""

    def __init__(self, message: str, fields: list[str]) -> None:
        super().__init__(message)
        self.fields = fields


def _invalid_fields(error: ValueError) -> list[str]:
    return list(getattr(error, "fields", []))


def _to_reservation_request(draft: ReservationDraft) -> ReservationRequest:
    """Convert validated free-text slots into the domain request object."""
    try:
        reservation_date = date_type.fromisoformat(str(draft["date"]))
    except ValueError as error:
        raise _DraftFieldError(
            "I could not read that date. Please use YYYY-MM-DD.", ["date"]
        ) from error

    start_time = _parse_time(draft["start_time"], "start_time")
    end_time = _parse_time(draft["end_time"], "end_time")
    if end_time <= start_time:
        raise _DraftFieldError(
            "The end time must be later than the start time.",
            ["start_time", "end_time"],
        )

    try:
        party_size = int(draft["party_size"])
    except (TypeError, ValueError) as error:
        raise _DraftFieldError(
            "Please give the party size as a number.", ["party_size"]
        ) from error
    if party_size <= 0:
        raise _DraftFieldError(
            "The party size must be at least one person.", ["party_size"]
        )

    return ReservationRequest(
        customer_name=str(draft["customer_name"]).strip(),
        customer_contact=str(draft["customer_contact"]).strip(),
        car_number=str(draft["car_number"]).strip(),
        space_name=str(draft["space_name"]).strip(),
        date=reservation_date,
        start_time=start_time,
        end_time=end_time,
        party_size=party_size,
    )


def _parse_time(value: Any, field: str) -> time_type:
    try:
        return time_type.fromisoformat(str(value))
    except ValueError as error:
        raise _DraftFieldError(
            f"I could not read that time. Please use HH:MM for the "
            f"{field.replace('_', ' ')}.",
            [field],
        ) from error


def _slot_rejected(message: str, clear: list[str]) -> dict[str, Any]:
    """Report the rejection and drop the whole draft so it is restated cleanly."""
    return {
        "messages": [AIMessage(content=f"{message} Please send corrected details.")],
        "missing_fields": clear,
        "draft": {},
        "stage": "slot_rejected",
    }


def _normalize_decision(payload: Any) -> dict[str, Any]:
    """Accept either a plain verdict string or a structured decision payload."""
    if isinstance(payload, str):
        payload = {"decision": payload}
    if not isinstance(payload, dict):
        raise ValueError("Administrator decision payload must be a mapping or a string.")
    verdict = str(payload.get("decision", "")).strip().lower()
    if verdict not in {"approve", "refuse"}:
        raise ValueError("Administrator decision must be 'approve' or 'refuse'.")
    note = payload.get("note")
    return {
        "decision": verdict,
        "note": note.strip() if isinstance(note, str) and note.strip() else None,
        "decided_by": str(payload.get("decided_by") or "administrator"),
        "decided_at": datetime.now().isoformat(timespec="seconds"),
    }
