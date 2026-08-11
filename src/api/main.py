"""FastAPI application for the Harborview Studios booking assistant."""

from __future__ import annotations

from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.api.dependencies import get_orchestrator
from src.chat.orchestrator import ChatOrchestrator


class ChatRequest(BaseModel):
	"""Request payload for a grounded documentation question."""

	question: str = Field(min_length=1, description="Question for the booking assistant")

	@field_validator("question")
	@classmethod
	def question_must_not_be_blank(cls, value: str) -> str:
		normalized_value = value.strip()
		if not normalized_value:
			raise ValueError("Question must not be blank.")
		return normalized_value


class UsageResponse(BaseModel):
	"""Token usage returned by the configured chat provider."""

	prompt_tokens: int
	completion_tokens: int
	total_tokens: int


class CitationResponse(BaseModel):
	"""Metadata identifying a source used for the answer."""

	source: str
	heading: str | None = None
	distance: float


class ChatResponseModel(BaseModel):
	"""Public response that omits the retrieved chunk contents."""

	answer: str
	usage: UsageResponse | None = None
	citations: list[CitationResponse]


class HealthResponse(BaseModel):
	status: str


app = FastAPI(
	title="Harborview Studios Booking Assistant",
	version="0.1.0",
	description="A grounded RAG API for Harborview Studios booking information.",
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
	"""Report process liveness without requiring external services."""
	return HealthResponse(status="ok")


@app.post("/chat", response_model=ChatResponseModel, tags=["chat"])
def chat(
	request: ChatRequest,
	orchestrator: ChatOrchestrator = Depends(get_orchestrator),
) -> ChatResponseModel:
	"""Answer a question using only the retrieved static documentation."""
	try:
		response = orchestrator.answer(request.question)
	except Exception as error:
		raise HTTPException(status_code=500, detail="Unable to process the question.") from error

	usage = None
	if response.usage is not None:
		usage = UsageResponse(
			prompt_tokens=response.usage.prompt_tokens,
			completion_tokens=response.usage.completion_tokens,
			total_tokens=response.usage.total_tokens,
		)

	citations = [
		CitationResponse(
			source=str(chunk["source"]),
			heading=_citation_heading(chunk.get("metadata")),
			distance=float(chunk["distance"]),
		)
		for chunk in response.chunks
	]
	return ChatResponseModel(answer=response.answer, usage=usage, citations=citations)


def _citation_heading(metadata: Any) -> str | None:
	if not isinstance(metadata, dict):
		return None
	heading = metadata.get("heading")
	return heading if isinstance(heading, str) and heading else None