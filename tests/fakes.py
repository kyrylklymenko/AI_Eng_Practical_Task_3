"""In-memory doubles for every external component of the booking pipeline.

They implement the same contracts as the real collaborators, so the graph under
test exercises its real routing, state reducers and interrupt handling without
PostgreSQL, OpenRouter credentials or a spawned MCP subprocess.
"""

from __future__ import annotations

import threading
from dataclasses import replace
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any

from src.chat.orchestrator import ChatResponse
from src.graph.understanding import TurnUnderstanding
from src.reservations import (
    ApprovalAlreadyDecidedError,
    ApprovalRequest,
    ApprovalRequestNotFoundError,
    Reservation,
    ReservationRequest,
    ReservationUnavailableError,
    SpaceNotFoundError,
)


SPACES = {
    "Studio A": (8, Decimal("45.00")),
    "Studio B": (4, Decimal("30.00")),
    "Conference Room": (12, Decimal("60.00")),
    "Event Hall": (50, Decimal("150.00")),
}


class ScriptedUnderstander:
    """Return a queued understanding per turn, or a fixed default."""

    def __init__(self, script: list[TurnUnderstanding] | None = None) -> None:
        self.script = list(script or [])
        self.calls: list[int] = []

    def understand(self, messages) -> TurnUnderstanding:
        self.calls.append(len(messages))
        if self.script:
            return self.script.pop(0)
        return TurnUnderstanding(intent="smalltalk")


class FakeOrchestrator:
    """Stand in for the RAG chat orchestrator."""

    def __init__(self, answer: str = "Parking is free for two hours.") -> None:
        self.answer_text = answer
        self.questions: list[str] = []

    def answer(self, question: str) -> ChatResponse:
        self.questions.append(question)
        return ChatResponse(
            answer=self.answer_text,
            usage=None,
            chunks=[
                {
                    "source": "Parking.md",
                    "content": "not returned",
                    "metadata": {"heading": "Visitor Parking"},
                    "distance": 0.11,
                }
            ],
        )


class FakeBookingBackend:
    """A thread-safe, in-memory replacement for the reservation database.

    It reproduces the behaviour the pipeline depends on: a slot can be held only
    once, refusal releases it again, and a decided request cannot be decided
    twice.
    """

    def __init__(self, available: set[tuple[str, date, time, time]] | None = None) -> None:
        self.lock = threading.Lock()
        self.available = set(
            available
            if available is not None
            else {("Studio A", date(2026, 8, 12), time(9), time(11))}
        )
        self.approvals: dict[int, ApprovalRequest] = {}
        self._next_id = 1

    # -- ReservationService contract -------------------------------------- #

    def create(self, request: ReservationRequest) -> Reservation:
        if request.space_name not in SPACES:
            raise SpaceNotFoundError(f"Space '{request.space_name}' was not found.")
        capacity, hourly_rate = SPACES[request.space_name]
        if request.party_size > capacity:
            raise ReservationUnavailableError(
                f"{request.space_name} has a maximum capacity of {capacity}."
            )
        key = (request.space_name, request.date, request.start_time, request.end_time)
        with self.lock:
            if key not in self.available:
                raise ReservationUnavailableError("The requested slot is not available.")
            self.available.discard(key)
            identifier = self._next_id
            self._next_id += 1
            self.approvals[identifier] = ApprovalRequest(
                id=identifier,
                reservation_id=identifier,
                status="PENDING",
                customer_name=request.customer_name,
                car_number=request.car_number,
                space_name=request.space_name,
                date=request.date,
                start_time=request.start_time,
                end_time=request.end_time,
                party_size=request.party_size,
                hourly_rate=hourly_rate,
                created_at=datetime(2026, 8, 11, 10, 30),
                decision_note=None,
                decided_at=None,
                decided_by=None,
            )
        return Reservation(
            id=identifier,
            approval_request_id=identifier,
            approval_status="PENDING",
            car_number=request.car_number,
            space_name=request.space_name,
            date=request.date,
            start_time=request.start_time,
            end_time=request.end_time,
            party_size=request.party_size,
            hourly_rate=hourly_rate,
            created_at=datetime(2026, 8, 11, 10, 30),
        )

    # -- ApprovalService contract ----------------------------------------- #

    def get(self, approval_request_id: int) -> ApprovalRequest:
        with self.lock:
            approval = self.approvals.get(approval_request_id)
        if approval is None:
            raise ApprovalRequestNotFoundError("Approval request was not found.")
        return approval

    def list_pending(self) -> list[ApprovalRequest]:
        with self.lock:
            return [a for a in self.approvals.values() if a.status == "PENDING"]

    def approve(self, approval_request_id: int, note: str | None = None, decided_by: str = "administrator"):
        return self._decide(approval_request_id, "APPROVED", note, decided_by)

    def refuse(self, approval_request_id: int, note: str | None = None, decided_by: str = "administrator"):
        return self._decide(approval_request_id, "REFUSED", note, decided_by)

    def _decide(self, approval_request_id: int, status: str, note, decided_by):
        with self.lock:
            approval = self.approvals.get(approval_request_id)
            if approval is None:
                raise ApprovalRequestNotFoundError("Approval request was not found.")
            if approval.status != "PENDING":
                raise ApprovalAlreadyDecidedError("Approval request has already been decided.")
            updated = replace(
                approval,
                status=status,
                decision_note=note,
                decided_at=datetime(2026, 8, 12, 9, 30),
                decided_by=decided_by,
            )
            self.approvals[approval_request_id] = updated
            if status == "REFUSED":
                self.available.add(
                    (approval.space_name, approval.date, approval.start_time, approval.end_time)
                )
        return updated


class FakeApprovalAgent:
    """A deterministic replacement for the LangChain administrator agent.

    It preserves the essential property under test: the agent never decides on
    its own, it only applies the explicit human verdict through the service.
    """

    def __init__(self, service: FakeBookingBackend, error: Exception | None = None) -> None:
        self.service = service
        self.error = error
        self.decisions: list[tuple[int, str, str | None]] = []

    def decide(self, approval_request_id: int, decision: str, note: str | None = None) -> str:
        self.decisions.append((approval_request_id, decision, note))
        if self.error is not None:
            raise self.error
        if decision == "approve":
            self.service.approve(approval_request_id, note)
        else:
            self.service.refuse(approval_request_id, note)
        return f"Reservation request {approval_request_id} was {decision}d."


class RecordingWriter:
    """Capture what the recording node would hand to the MCP server."""

    def __init__(self, error: Exception | None = None) -> None:
        self.records: list[dict[str, Any]] = []
        self.error = error
        self.lock = threading.Lock()

    def write(self, customer_name: str, car_number: str, reservation_period: str, approval_time: str) -> str:
        if self.error is not None:
            raise self.error
        with self.lock:
            self.records.append(
                {
                    "customer_name": customer_name,
                    "car_number": car_number,
                    "reservation_period": reservation_period,
                    "approval_time": approval_time,
                }
            )
        return f"Confirmed reservation written ({len(self.records)})."


def reservation_understanding(**overrides) -> TurnUnderstanding:
    """A complete reservation turn, optionally with fields blanked out."""
    values: dict[str, Any] = {
        "intent": "reservation",
        "customer_name": "Avery Morgan",
        "customer_contact": "avery@example.com",
        "car_number": "AB123CD",
        "space_name": "Studio A",
        "date": "2026-08-12",
        "start_time": "09:00",
        "end_time": "11:00",
        "party_size": 6,
    }
    values.update(overrides)
    return TurnUnderstanding(**values)
