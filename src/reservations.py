"""Transactional reservation creation for the dynamic booking data."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal

from psycopg2.extensions import connection as Connection

from src.db import get_connection


class ReservationError(Exception):
    """Base exception for rejected reservation requests."""


class SpaceNotFoundError(ReservationError):
    """Raised when a requested space does not exist."""


class ReservationUnavailableError(ReservationError):
    """Raised when the requested slot cannot be reserved."""


@dataclass(frozen=True)
class ReservationRequest:
    customer_name: str
    customer_contact: str
    space_name: str
    date: date
    start_time: time
    end_time: time
    party_size: int


@dataclass(frozen=True)
class Reservation:
    id: int
    space_name: str
    date: date
    start_time: time
    end_time: time
    party_size: int
    hourly_rate: Decimal
    created_at: datetime


class ReservationService:
    """Persist reservations only for available, capacity-compatible slots."""

    def __init__(self, connection_factory=get_connection) -> None:
        self.connection_factory = connection_factory

    def create(self, request: ReservationRequest) -> Reservation:
        with self.connection_factory() as connection:
            return self._create_in_transaction(connection, request)

    @staticmethod
    def _create_in_transaction(
        connection: Connection, request: ReservationRequest
    ) -> Reservation:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT id, capacity, hourly_rate
                FROM spaces
                WHERE name = %s;
                """,
                (request.space_name,),
            )
            space = cursor.fetchone()
            if space is None:
                raise SpaceNotFoundError(f"Space '{request.space_name}' was not found.")

            space_id, capacity, hourly_rate = space
            if request.party_size > capacity:
                raise ReservationUnavailableError(
                    f"{request.space_name} has a maximum capacity of {capacity}."
                )

            cursor.execute(
                """
                SELECT id, is_available
                FROM availability
                WHERE space_id = %s
                  AND date = %s
                  AND start_time = %s
                  AND end_time = %s
                FOR UPDATE;
                """,
                (space_id, request.date, request.start_time, request.end_time),
            )
            availability = cursor.fetchone()
            if availability is None or not availability[1]:
                raise ReservationUnavailableError("The requested slot is not available.")

            cursor.execute(
                """
                INSERT INTO reservations (
                    space_id,
                    customer_name,
                    customer_contact,
                    date,
                    start_time,
                    end_time,
                    party_size
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING id, created_at;
                """,
                (
                    space_id,
                    request.customer_name,
                    request.customer_contact,
                    request.date,
                    request.start_time,
                    request.end_time,
                    request.party_size,
                ),
            )
            reservation_id, created_at = cursor.fetchone()
            cursor.execute(
                "UPDATE availability SET is_available = FALSE WHERE id = %s;",
                (availability[0],),
            )

        return Reservation(
            id=reservation_id,
            space_name=request.space_name,
            date=request.date,
            start_time=request.start_time,
            end_time=request.end_time,
            party_size=request.party_size,
            hourly_rate=hourly_rate,
            created_at=created_at,
        )