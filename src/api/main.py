"""FastAPI application for the Harborview Studios booking assistant."""

from __future__ import annotations

from datetime import date, datetime, time
from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.api.dependencies import get_orchestrator, get_reservation_service
from src.chat.orchestrator import ChatOrchestrator
from src.reservations import (
	ReservationService,
	ReservationUnavailableError,
	ReservationRequest as ReservationCreateRequest,
	SpaceNotFoundError,
)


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


class ReservationRequest(BaseModel):
	"""Customer details and an exact available slot to reserve."""

	customer_name: str = Field(min_length=1, max_length=200)
	customer_contact: str = Field(min_length=1, max_length=320)
	space_name: str = Field(min_length=1, max_length=200)
	date: date
	start_time: time
	end_time: time
	party_size: int = Field(gt=0)

	@field_validator("customer_name", "customer_contact", "space_name")
	@classmethod
	def fields_must_not_be_blank(cls, value: str) -> str:
		normalized_value = value.strip()
		if not normalized_value:
			raise ValueError("Value must not be blank.")
		return normalized_value

	@field_validator("end_time")
	@classmethod
	def end_time_must_follow_start_time(cls, value: time, info) -> time:
		start_time = info.data.get("start_time")
		if start_time is not None and value <= start_time:
			raise ValueError("End time must be later than start time.")
		return value


class ReservationResponse(BaseModel):
	"""Reservation confirmation that intentionally excludes customer contact data."""

	id: int
	space_name: str
	date: date
	start_time: time
	end_time: time
	party_size: int
	hourly_rate: float
	created_at: datetime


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


@app.post("/reservations", response_model=ReservationResponse, status_code=201, tags=["reservations"])
def create_reservation(
	request: ReservationRequest,
	service: ReservationService = Depends(get_reservation_service),
) -> ReservationResponse:
	"""Create a reservation for an exact available time slot."""
	try:
		reservation = service.create(
			ReservationCreateRequest(
				customer_name=request.customer_name,
				customer_contact=request.customer_contact,
				space_name=request.space_name,
				date=request.date,
				start_time=request.start_time,
				end_time=request.end_time,
				party_size=request.party_size,
			)
		)
	except SpaceNotFoundError as error:
		raise HTTPException(status_code=404, detail="Requested space was not found.") from error
	except ReservationUnavailableError as error:
		raise HTTPException(status_code=409, detail=str(error)) from error
	except Exception as error:
		raise HTTPException(status_code=500, detail="Unable to create the reservation.") from error

	return ReservationResponse(
		id=reservation.id,
		space_name=reservation.space_name,
		date=reservation.date,
		start_time=reservation.start_time,
		end_time=reservation.end_time,
		party_size=reservation.party_size,
		hourly_rate=float(reservation.hourly_rate),
		created_at=reservation.created_at,
	)


def _citation_heading(metadata: Any) -> str | None:
	if not isinstance(metadata, dict):
		return None
	heading = metadata.get("heading")
	return heading if isinstance(heading, str) and heading else None