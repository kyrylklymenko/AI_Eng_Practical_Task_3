"""Workflow tests for the LangGraph orchestration.

These exercise the compiled graph itself - real routing, real state reducers and
the real ``interrupt``/``Command(resume=...)`` cycle - with fake collaborators
standing in for PostgreSQL, OpenRouter and the MCP subprocess.
"""

from __future__ import annotations

from datetime import date, time

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from src.graph.builder import BookingGraphDependencies
from src.graph.pipeline import BookingPipeline
from src.graph.registry import InMemoryThreadRegistry
from src.graph.understanding import TurnUnderstanding
from src.reservations import ApprovalAlreadyDecidedError
from tests.fakes import (
    FakeApprovalAgent,
    FakeBookingBackend,
    FakeOrchestrator,
    RecordingWriter,
    ScriptedUnderstander,
    reservation_understanding,
)


@pytest.fixture
def harness():
    """A pipeline whose collaborators are all inspectable fakes."""

    def build(script=None, agent_error=None, writer_error=None, backend=None):
        booking = backend or FakeBookingBackend()
        understander = ScriptedUnderstander(script)
        orchestrator = FakeOrchestrator()
        writer = RecordingWriter(error=writer_error)
        registry = InMemoryThreadRegistry()
        deps = BookingGraphDependencies(
            understander=understander,
            orchestrator=orchestrator,
            reservation_service=booking,
            approval_service=booking,
            approval_agent=FakeApprovalAgent(booking, error=agent_error),
            reservation_writer=writer,
            thread_registry=registry,
        )
        pipeline = BookingPipeline(deps, checkpointer=InMemorySaver())
        return pipeline, deps, booking, writer, registry, orchestrator

    return build


# --------------------------------------------------------------------------- #
# User-interaction node
# --------------------------------------------------------------------------- #


def test_question_turn_routes_to_rag_and_stops(harness):
    pipeline, _, _, writer, _, orchestrator = harness(
        script=[TurnUnderstanding(intent="question")]
    )

    result = pipeline.send("t-question", "Where can I park?")

    assert result.status == "answered"
    assert result.answer == "Parking is free for two hours."
    assert orchestrator.questions == ["Where can I park?"]
    assert result.citations == [
        {"source": "Parking.md", "heading": "Visitor Parking", "distance": 0.11}
    ]
    assert result.approval_request_id is None
    assert writer.records == []


def test_smalltalk_turn_stays_in_scope_without_retrieval(harness):
    pipeline, _, _, _, _, orchestrator = harness(
        script=[TurnUnderstanding(intent="smalltalk")]
    )

    result = pipeline.send("t-smalltalk", "hello there")

    assert result.status == "answered"
    assert "reservation requests" in result.answer
    assert orchestrator.questions == []


# --------------------------------------------------------------------------- #
# Slot filling across turns
# --------------------------------------------------------------------------- #


def test_missing_details_pause_the_booking_until_the_user_supplies_them(harness):
    pipeline, _, booking, _, _, _ = harness(
        script=[
            reservation_understanding(car_number=None, customer_contact=None),
            reservation_understanding(),
        ]
    )

    first = pipeline.send("t-slots", "I want Studio A on 2026-08-12 from 09:00 to 11:00")

    assert first.status == "needs_details"
    assert first.missing_fields == ["customer_contact", "car_number"]
    assert booking.approvals == {}

    second = pipeline.send("t-slots", "avery@example.com, car AB123CD")

    assert second.status == "awaiting_approval"
    assert second.approval_request_id == 1
    # The reducer accumulated slots from both turns rather than replacing them.
    assert pipeline.snapshot("t-slots")["draft"]["car_number"] == "AB123CD"


def test_unavailable_slot_is_reported_and_never_reaches_the_administrator(harness):
    pipeline, _, booking, writer, _, _ = harness(
        script=[reservation_understanding(date="2026-12-24")]
    )

    result = pipeline.send("t-unavailable", "Book Studio A on 2026-12-24")

    assert result.status == "slot_rejected"
    assert "not available" in result.answer
    assert result.approval_request_id is None
    assert booking.approvals == {}
    assert writer.records == []


def test_capacity_violation_is_rejected_before_any_hold(harness):
    pipeline, _, booking, _, _, _ = harness(
        script=[reservation_understanding(space_name="Studio B", party_size=6)]
    )

    result = pipeline.send("t-capacity", "Studio B for six people")

    assert result.status == "slot_rejected"
    assert "maximum capacity of 4" in result.answer
    assert booking.available  # the slot was never taken


def test_malformed_date_is_caught_before_the_database_is_touched(harness):
    pipeline, _, booking, _, _, _ = harness(
        script=[reservation_understanding(date="12/08/2026")]
    )

    result = pipeline.send("t-baddate", "book it for 12/08/2026")

    assert result.status == "slot_rejected"
    assert "YYYY-MM-DD" in result.answer
    assert booking.approvals == {}


# --------------------------------------------------------------------------- #
# Human-in-the-loop approval
# --------------------------------------------------------------------------- #


def test_approval_pauses_the_graph_with_an_administrator_payload(harness):
    pipeline, _, booking, writer, registry, _ = harness(
        script=[reservation_understanding()]
    )

    result = pipeline.send("t-hitl", "Book Studio A")

    assert result.status == "awaiting_approval"
    assert result.interrupt["approval_request_id"] == 1
    assert result.interrupt["customer_name"] == "Avery Morgan"
    assert result.interrupt["space_name"] == "Studio A"
    assert result.interrupt["question"].startswith("Approve or refuse")
    # Held, but deliberately not yet decided or recorded.
    assert booking.get(1).status == "PENDING"
    assert writer.records == []
    assert registry.thread_for(1) == "t-hitl"
    assert pipeline.pending_interrupt("t-hitl") is not None


def test_approval_resumes_the_thread_and_records_through_the_writer(harness):
    pipeline, deps, booking, writer, _, _ = harness(script=[reservation_understanding()])
    pipeline.send("t-approve", "Book Studio A")

    result = pipeline.decide("t-approve", "approve", note="Approved for the workshop.")

    assert result.status == "approved"
    assert result.approval_status == "APPROVED"
    assert deps.approval_agent.decisions == [(1, "approve", "Approved for the workshop.")]
    assert writer.records == [
        {
            "customer_name": "Avery Morgan",
            "car_number": "AB123CD",
            "reservation_period": "2026-08-12 09:00-11:00",
            "approval_time": "2026-08-12 09:30:00",
        }
    ]
    assert "approved and recorded" in result.answer
    assert "Approved for the workshop." in result.answer
    assert pipeline.pending_interrupt("t-approve") is None


def test_refusal_releases_the_slot_and_records_nothing(harness):
    pipeline, deps, booking, writer, _, _ = harness(script=[reservation_understanding()])
    pipeline.send("t-refuse", "Book Studio A")

    result = pipeline.decide("t-refuse", "refuse", note="Double booked.")

    assert result.status == "refused"
    assert result.approval_status == "REFUSED"
    assert writer.records == []
    assert "refused" in result.answer
    assert ("Studio A", date(2026, 8, 12), time(9), time(11)) in booking.available


def test_decision_on_a_thread_that_is_not_paused_is_rejected(harness):
    pipeline, _, _, _, _, _ = harness(script=[TurnUnderstanding(intent="question")])
    pipeline.send("t-open", "Where can I park?")

    with pytest.raises(LookupError):
        pipeline.decide("t-open", "approve")


def test_second_decision_on_the_same_thread_cannot_double_decide(harness):
    pipeline, _, booking, writer, _, _ = harness(script=[reservation_understanding()])
    pipeline.send("t-once", "Book Studio A")
    pipeline.decide("t-once", "approve")

    with pytest.raises(LookupError):
        pipeline.decide("t-once", "refuse")

    assert booking.get(1).status == "APPROVED"
    assert len(writer.records) == 1


def test_invalid_verdict_is_rejected_before_touching_the_graph(harness):
    pipeline, _, _, _, _, _ = harness(script=[reservation_understanding()])
    pipeline.send("t-bad-verdict", "Book Studio A")

    with pytest.raises(ValueError):
        pipeline.decide("t-bad-verdict", "maybe")

    assert pipeline.pending_interrupt("t-bad-verdict") is not None


# --------------------------------------------------------------------------- #
# Failure handling in the tail of the pipeline
# --------------------------------------------------------------------------- #


def test_failed_export_does_not_lose_the_approval(harness):
    pipeline, _, booking, _, _, _ = harness(
        script=[reservation_understanding()], writer_error=OSError("disk full")
    )
    pipeline.send("t-export-fail", "Book Studio A")

    result = pipeline.decide("t-export-fail", "approve")

    assert booking.get(1).status == "APPROVED"
    assert result.export_warning == "Reservation approved, but the MCP export failed."
    assert "could not be updated" in result.answer
    assert result.error is not None


def test_agent_failure_is_reported_without_leaking_internals(harness):
    pipeline, _, booking, writer, _, _ = harness(
        script=[reservation_understanding()],
        agent_error=ApprovalAlreadyDecidedError("already decided"),
    )
    pipeline.send("t-agent-fail", "Book Studio A")

    result = pipeline.decide("t-agent-fail", "approve")

    assert result.status == "failed"
    assert "approval step failed" in result.answer
    assert "already decided" not in result.answer
    assert writer.records == []


# --------------------------------------------------------------------------- #
# Persistence and isolation
# --------------------------------------------------------------------------- #


def test_threads_are_isolated_from_each_other(harness):
    pipeline, _, booking, _, _, _ = harness(
        script=[
            reservation_understanding(),
            TurnUnderstanding(intent="question"),
        ],
        backend=FakeBookingBackend(
            available={
                ("Studio A", date(2026, 8, 12), time(9), time(11)),
                ("Studio B", date(2026, 8, 12), time(14), time(16)),
            }
        ),
    )
    booked = pipeline.send("thread-a", "Book Studio A")
    other = pipeline.send("thread-b", "Where can I park?")

    assert booked.status == "awaiting_approval"
    assert other.status == "answered"
    assert pipeline.pending_interrupt("thread-a") is not None
    assert pipeline.pending_interrupt("thread-b") is None


def test_conversation_state_survives_between_turns(harness):
    pipeline, _, _, _, _, _ = harness(
        script=[
            TurnUnderstanding(intent="question"),
            TurnUnderstanding(intent="question"),
        ]
    )
    pipeline.send("t-history", "Where can I park?")
    pipeline.send("t-history", "And the cancellation policy?")

    messages = pipeline.snapshot("t-history")["messages"]

    assert [message.type for message in messages] == ["human", "ai", "human", "ai"]
