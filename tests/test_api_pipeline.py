"""HTTP contract of the orchestrated pipeline endpoints.

The pipeline itself is real - a compiled graph with a real checkpointer - while
its collaborators are fakes, so these tests cover the wiring between FastAPI and
LangGraph without any external service.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from src.api.dependencies import (
    get_approval_service,
    get_pipeline,
    get_thread_registry,
)
from src.api.main import app
from src.graph.builder import BookingGraphDependencies
from src.graph.pipeline import BookingPipeline
from src.graph.registry import InMemoryThreadRegistry
from tests.fakes import (
    FakeApprovalAgent,
    FakeBookingBackend,
    FakeOrchestrator,
    RecordingWriter,
    ScriptedUnderstander,
    reservation_understanding,
)
from src.graph.understanding import TurnUnderstanding


@pytest.fixture
def client():
    booking = FakeBookingBackend()
    understander = ScriptedUnderstander()
    writer = RecordingWriter()
    registry = InMemoryThreadRegistry()
    deps = BookingGraphDependencies(
        understander=understander,
        orchestrator=FakeOrchestrator(),
        reservation_service=booking,
        approval_service=booking,
        approval_agent=FakeApprovalAgent(booking),
        reservation_writer=writer,
        thread_registry=registry,
    )
    pipeline = BookingPipeline(deps, checkpointer=InMemorySaver())

    app.dependency_overrides[get_pipeline] = lambda: pipeline
    app.dependency_overrides[get_thread_registry] = lambda: registry
    app.dependency_overrides[get_approval_service] = lambda: booking
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client, understander, booking, writer
    app.dependency_overrides.clear()


def test_question_turn_returns_answer_and_citations(client):
    test_client, understander, _, _ = client
    understander.script = [TurnUnderstanding(intent="question")]

    response = test_client.post(
        "/conversations/api-1/messages", json={"message": "Where can I park?"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["answer"] == "Parking is free for two hours."
    assert body["citations"][0]["source"] == "Parking.md"
    assert body["pending_approval"] is None


@pytest.mark.parametrize("payload", [{}, {"message": "   "}])
def test_blank_messages_are_rejected(client, payload):
    test_client, _, _, _ = client

    response = test_client.post("/conversations/api-2/messages", json=payload)

    assert response.status_code == 422


def test_full_booking_flow_over_http(client):
    test_client, understander, booking, writer = client
    understander.script = [reservation_understanding()]

    held = test_client.post(
        "/conversations/api-3/messages", json={"message": "Book Studio A"}
    ).json()

    assert held["status"] == "awaiting_approval"
    assert held["approval_request_id"] == 1
    assert held["pending_approval"]["customer_name"] == "Avery Morgan"

    pending = test_client.get("/admin/graph/pending").json()
    assert pending[0]["approval_request_id"] == 1
    assert pending[0]["thread_id"] == "api-3"

    decided = test_client.post(
        "/admin/graph/approvals/1/decision",
        json={"decision": "approve", "note": "Approved."},
    ).json()

    assert decided["approval_status"] == "APPROVED"
    assert decided["status"] == "approved"
    assert len(writer.records) == 1
    assert test_client.get("/admin/graph/pending").json() == []


def test_decision_for_an_unknown_approval_request_is_not_found(client):
    test_client, _, _, _ = client

    response = test_client.post(
        "/admin/graph/approvals/404/decision", json={"decision": "approve"}
    )

    assert response.status_code == 404


def test_second_decision_conflicts_instead_of_double_booking(client):
    test_client, understander, _, writer = client
    understander.script = [reservation_understanding()]
    test_client.post("/conversations/api-4/messages", json={"message": "Book Studio A"})
    test_client.post("/admin/graph/approvals/1/decision", json={"decision": "approve"})

    repeat = test_client.post(
        "/admin/graph/approvals/1/decision", json={"decision": "refuse"}
    )

    assert repeat.status_code == 409
    assert len(writer.records) == 1


def test_invalid_decision_value_is_rejected_by_validation(client):
    test_client, understander, _, _ = client
    understander.script = [reservation_understanding()]
    test_client.post("/conversations/api-5/messages", json={"message": "Book Studio A"})

    response = test_client.post(
        "/admin/graph/approvals/1/decision", json={"decision": "maybe"}
    )

    assert response.status_code == 422


def test_conversation_state_is_readable_and_unknown_threads_are_not_found(client):
    test_client, understander, _, _ = client
    understander.script = [reservation_understanding()]
    test_client.post("/conversations/api-6/messages", json={"message": "Book Studio A"})

    found = test_client.get("/conversations/api-6")
    missing = test_client.get("/conversations/never-existed")

    assert found.status_code == 200
    assert found.json()["status"] == "awaiting_approval"
    assert found.json()["pending_approval"]["approval_request_id"] == 1
    assert missing.status_code == 404
