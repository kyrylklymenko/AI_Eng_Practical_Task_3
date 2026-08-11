from types import SimpleNamespace
from datetime import date, datetime, time

import pytest
from fastapi.testclient import TestClient

from src.api.dependencies import get_orchestrator, get_reservation_service
from src.api.main import app
from src.chat.orchestrator import ChatResponse
from src.reservations import (
    Reservation,
    ReservationUnavailableError,
    SpaceNotFoundError,
)


class FakeOrchestrator:
    def __init__(self, response: ChatResponse | None = None, error: Exception | None = None):
        self.response = response
        self.error = error
        self.questions: list[str] = []

    def answer(self, question: str) -> ChatResponse:
        self.questions.append(question)
        if self.error is not None:
            raise self.error
        assert self.response is not None
        return self.response


class FakeReservationService:
    def __init__(self, reservation: Reservation | None = None, error: Exception | None = None):
        self.reservation = reservation
        self.error = error
        self.requests = []

    def create(self, request):
        self.requests.app end(request)
        if self.error is not None:
            raise self.error
        assert self.reservation is not None
        return self.reservation


@pytest.fixture
def client():
    fake_orchestrator = FakeOrchestrator(
        response=ChatResponse(answer="Default answer", usage=None, chunks=[])
    )
    app.dependency_overrides[get_orchestrator] = lambda: fake_orchestrator
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client, fake_orchestrator
    app.dependency_overrides.clear()


def test_health_is_available_without_external_services(client):
    test_client, _ = client

    response = test_client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_returns_answer_usage_and_citations_without_chunk_content():
    fake_orchestrator = FakeOrchestrator(
        response=ChatResponse(
            answer="Bookings require a 20% deposit for the Event Hall.",
            usage=SimpleNamespace(
                prompt_tokens=12,
                completion_tokens=8,
                total_tokens=20,
            ),
            chunks=[
                {
                    "source": "Booking Process.md",
                    "content": "Private source text that must not be returned.",
                    "metadata": {"heading": "How Booking Works"},
                    "distance": 0.123,
                }
            ],
        )
    )
    app.dependency_overrides[get_orchestrator] = lambda: fake_orchestrator

    with TestClient(app) as test_client:
        response = test_client.post("/chat", json={"question": "  What is the deposit?  "})

    app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json() == {
        "answer": "Bookings require a 20% deposit for the Event Hall.",
        "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        "citations": [
            {
                "source": "Booking Process.md",
                "heading": "How Booking Works",
                "distance": 0.123,
            }
        ],
    }
    assert "content" not in response.json()["citations"][0]
    assert fake_orchestrator.questions == ["What is the deposit?"]


@pytest.mark.parametrize("payload", [{}, {"question": "   "}])
def test_chat_rejects_missing_or_blank_questions(client, payload):
    test_client, fake_orchestrator = client

    response = test_client.post("/chat", json=payload)

    assert response.status_code == 422
    assert fake_orchestrator.questions == []


def test_chat_preserves_fallback_when_no_chunks_are_retrieved(client):
    test_client, fake_orchestrator = client
    fake_orchestrator.response = ChatResponse(
        answer="I don't know. Please contact the support desk or consult the documentation.",
        usage=None,
        chunks=[],
    )

    response = test_client.post("/chat", json={"question": "Something unknown"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "I don't know. Please contact the support desk or consult the documentation.",
        "usage": None,
        "citations": [],
    }


def test_chat_hides_unexpected_service_errors():
    fake_orchestrator = FakeOrchestrator(error=RuntimeError("database credentials leaked"))
    app.dependency_overrides[get_orchestrator] = lambda: fake_orchestrator

    with TestClient(app, raise_server_exceptions=False) as test_client:
        response = test_client.post("/chat", json={"question": "Where can I park?"})

    app.dependency_overrides.clear()
    assert response.status_code == 500
    assert response.json() == {"detail": "Unable to process the question."}


def test_create_reservation_returns_confirmation_without_contact_details():
    fake_service = FakeReservationService(
        reservation=Reservation(
            id=15,
            space_name="Studio A",
            date=date(2026, 8, 12),
            start_time=time(9),
            end_time=time(11),
            party_size=6,
            hourly_rate=45,
            created_at=datetime(2026, 8, 11, 10, 30),
        )
    )
    app.dependency_overrides[get_reservation_service] = lambda: fake_service

    with TestClient(app) as test_client:
        response = test_client.post(
            "/reservations",
            json={
                "customer_name": "  Avery Morgan  ",
                "customer_contact": "avery@example.com",
                "space_name": "  Studio A  ",
                "date": "2026-08-12",
                "start_time": "09:00:00",
                "end_time": "11:00:00",
                "party_size": 6,
            },
        )

    app.dependency_overrides.clear()
    assert response.status_code == 201
    assert response.json() == {
        "id": 15,
        "space_name": "Studio A",
        "date": "2026-08-12",
        "start_time": "09:00:00",
        "end_time": "11:00:00",
        "party_size": 6,
        "hourly_rate": 45.0,
        "created_at": "2026-08-11T10:30:00",
    }
    assert fake_service.requests[0].customer_name == "Avery Morgan"
    assert fake_service.requests[0].space_name == "Studio A"
    assert "customer_contact" not in response.json()


@pytest.mark.parametrize(
    "payload",
    [
        {"customer_name": "", "customer_contact": "a@example.com", "space_name": "Studio A", "date": "2026-08-12", "start_time": "09:00", "end_time": "11:00", "party_size": 2},
        {"customer_name": "Avery", "customer_contact": "a@example.com", "space_name": "Studio A", "date": "2026-08-12", "start_time": "11:00", "end_time": "09:00", "party_size": 2},
        {"customer_name": "Avery", "customer_contact": "a@example.com", "space_name": "Studio A", "date": "2026-08-12", "start_time": "09:00", "end_time": "11:00", "party_size": 0},
    ],
)
def test_create_reservation_rejects_invalid_input_before_calling_service(payload):
    fake_service = FakeReservationService()
    app.dependency_overrides[get_reservation_service] = lambda: fake_service

    with TestClient(app) as test_client:
        response = test_client.post("/reservations", json=payload)

    app.dependency_overrides.clear()
    assert response.status_code == 422
    assert fake_service.requests == []


@pytest.mark.parametrize(
    ("error", "status_code", "detail"),
    [
        (SpaceNotFoundError("unknown"), 404, "Requested space was not found."),
        (ReservationUnavailableError("The requested slot is not available."), 409, "The requested slot is not available."),
        (RuntimeError("database unavailable"), 500, "Unable to create the reservation."),
    ],
)
def test_create_reservation_maps_service_errors(error, status_code, detail):
    fake_service = FakeReservationService(error=error)
    app.dependency_overrides[get_reservation_service] = lambda: fake_service

    with TestClient(app, raise_server_exceptions=False) as test_client:
        response = test_client.post(
            "/reservations",
            json={
                "customer_name": "Avery",
                "customer_contact": "avery@example.com",
                "space_name": "Studio A",
                "date": "2026-08-12",
                "start_time": "09:00",
                "end_time": "11:00",
                "party_size": 2,
            },
        )

    app.dependency_overrides.clear()
    assert response.status_code == status_code
    assert response.json() == {"detail": detail}