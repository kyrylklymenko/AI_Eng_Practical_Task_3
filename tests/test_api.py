from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.api.dependencies import get_orchestrator
from src.api.main import app
from src.chat.orchestrator import ChatResponse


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