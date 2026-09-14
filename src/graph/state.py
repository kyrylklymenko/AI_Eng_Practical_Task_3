"""Typed state shared by every node of the booking graph."""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


REQUIRED_DRAFT_FIELDS = (
    "customer_name",
    "customer_contact",
    "car_number",
    "space_name",
    "date",
    "start_time",
    "end_time",
    "party_size",
)

FIELD_PROMPTS = {
    "customer_name": "your full name",
    "customer_contact": "an email address or phone number",
    "car_number": "your car registration number",
    "space_name": "which space you want (Studio A, Studio B, Conference Room or Event Hall)",
    "date": "the date (YYYY-MM-DD)",
    "start_time": "the start time (HH:MM)",
    "end_time": "the end time (HH:MM)",
    "party_size": "how many people will attend",
}

Intent = Literal["question", "reservation", "smalltalk"]

Stage = Literal[
    "answered",
    "needs_details",
    "slot_rejected",
    "awaiting_approval",
    "approved",
    "refused",
    "failed",
]


class ReservationDraft(TypedDict, total=False):
    """Reservation slots collected across conversation turns."""

    customer_name: str
    customer_contact: str
    car_number: str
    space_name: str
    date: str
    start_time: str
    end_time: str
    party_size: int


def merge_draft(
    current: ReservationDraft | None, update: ReservationDraft | None
) -> ReservationDraft:
    """Reducer that accumulates non-empty slots instead of replacing the draft."""
    if update is None:
        return current or {}
    if update == {}:
        # An explicit empty dict resets the draft after a completed booking.
        return {}
    merged: ReservationDraft = dict(current or {})  # type: ignore[assignment]
    for key, value in update.items():
        if value not in (None, ""):
            merged[key] = value  # type: ignore[literal-required]        
    return merged


class BookingState(TypedDict, total=False):
    """Everything the pipeline needs to carry between nodes and across turns."""

    # --- user interaction ---
    messages: Annotated[list[AnyMessage], add_messages]
    intent: Intent
    citations: list[dict[str, Any]]
    usage: dict[str, int] | None

    # --- reservation slot filling ---
    draft: Annotated[ReservationDraft, merge_draft]
    missing_fields: list[str]

    # --- human-in-the-loop approval ---
    thread_id: str
    reservation_id: int | None
    approval_request_id: int | None
    approval_status: str | None
    decision: dict[str, Any] | None
    agent_message: str | None

    # --- MCP recording ---
    export_path: str | None
    export_warning: str | None

    # --- control / observability ---
    stage: Stage
    error: str | None
