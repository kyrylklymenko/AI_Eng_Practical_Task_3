"""Transactional reservation creation for the dynamic booking data."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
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


class ApprovalRequestNotFoundError(ReservationError):
    """Raised when an approval request does not exist."""


class ApprovalAlreadyDecidedError(ReservationError):
    """Raised when a non-pending approval request is decided again."""


@dataclass(frozen=True)
class ReservationRequest:
    customer_name: str
    customer_contact: str
    car_number: str
    space_name: str
    date: date
    start_time: time
    end_time: time
    party_size: int


@dataclass(frozen=True)
class Reservation:
    id: int
    approval_request_id: int
    approval_status: str
    car_number: str
    space_name: str
    date: date
    start_time: time
    end_time: time
    party_size: int
    hourly_rate: Decimal
    created_at: datetime


@dataclass(frozen=True)
class ApprovalRequest:
    id: int
    reservation_id: int
    status: str
    customer_name: str
    car_number: str
    space_name: str
    date: date
    start_time: time
    end_time: time
    party_size: int
    hourly_rate: Decimal
    created_at: datetime
    decision_note: str | None
    decided_at: datetime | None
    decided_by: str | None
    export_warning: str | None = None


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
                    car_number,
                    date,
                    start_time,
                    end_time,
                    party_size,
                    approval_status
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'PENDING')
                RETURNING id, approval_status, created_at;
                """,
                (
                    space_id,
                    request.customer_name,
                    request.customer_contact,
                    request.car_number,
                    request.date,
                    request.start_time,
                    request.end_time,
                    request.party_size,
                ),
            )
            reservation_row = cursor.fetchone()
            if reservation_row is None:
                raise RuntimeError("Reservation creation did not return a result.")
            reservation_id, approval_status, created_at = reservation_row
            cursor.execute(
                """
                INSERT INTO approval_requests (reservation_id)
                VALUES (%s)
                RETURNING id;
                """,
                (reservation_id,),
            )
            approval_row = cursor.fetchone()
            if approval_row is None:
                raise RuntimeError("Approval request creation did not return a result.")
            approval_request_id = approval_row[0]
            cursor.execute(
                "UPDATE availability SET is_available = FALSE WHERE id = %s;",
                (availability[0],),
            )

        return Reservation(
            id=reservation_id,
            approval_request_id=approval_request_id,
            approval_status=approval_status,
            car_number=request.car_number,
            space_name=request.space_name,
            date=request.date,
            start_time=request.start_time,
            end_time=request.end_time,
            party_size=request.party_size,
            hourly_rate=hourly_rate,
            created_at=created_at,
        )


class ApprovalService:
    """Manage administrator decisions for held reservation requests."""

    def __init__(self, connection_factory=get_connection, exporter=None) -> None:
        self.connection_factory = connection_factory
        self.exporter = exporter

    def get(self, approval_request_id: int) -> ApprovalRequest:
        with self.connection_factory() as connection:
            with connection.cursor() as cursor:
                return self._get_with_cursor(cursor, approval_request_id)

    def list_pending(self) -> list[ApprovalRequest]:
        with self.connection_factory() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                          SELECT ar.id, ar.reservation_id, ar.status, r.customer_name,
                              r.car_number, s.name, r.date, r.start_time, r.end_time,
                              r.party_size, s.hourly_rate,
                           r.created_at, ar.decision_note, ar.decided_at, ar.decided_by
                    FROM approval_requests ar
                    JOIN reservations r ON r.id = ar.reservation_id
                    JOIN spaces s ON s.id = r.space_id
                    WHERE ar.status = 'PENDING'
                    ORDER BY ar.id;
                    """
                )
                return [self._approval_from_row(row) for row in cursor.fetchall()]

    def approve(
        self, approval_request_id: int, note: str | None = None, decided_by: str = "administrator"
    ) -> ApprovalRequest:
        approval = self._decide(approval_request_id, "APPROVED", note, decided_by)
        if self.exporter is None:
            return approval
        try:
            self.exporter.export(approval)
        except Exception:
            return replace(approval, export_warning="Reservation approved, but file export failed.")
        return approval

    def refuse(
        self, approval_request_id: int, note: str | None = None, decided_by: str = "administrator"
    ) -> ApprovalRequest:
        return self._decide(approval_request_id, "REFUSED", note, decided_by)

    def _decide(
        self, approval_request_id: int, status: str, note: str | None, decided_by: str
    ) -> ApprovalRequest:
        with self.connection_factory() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT ar.reservation_id, ar.status, r.space_id, r.date,
                           r.start_time, r.end_time
                    FROM approval_requests ar
                    JOIN reservations r ON r.id = ar.reservation_id
                    WHERE ar.id = %s
                    FOR UPDATE OF ar, r;
                    """,
                    (approval_request_id,),
                )
                decision_target = cursor.fetchone()
                if decision_target is None:
                    raise ApprovalRequestNotFoundError("Approval request was not found.")

                reservation_id, current_status, space_id, reservation_date, start_time, end_time = decision_target
                if current_status != "PENDING":
                    raise ApprovalAlreadyDecidedError("Approval request has already been decided.")

                cursor.execute(
                    """
                    UPDATE approval_requests
                    SET status = %s, decision_note = %s, decided_at = NOW(), decided_by = %s
                    WHERE id = %s;
                    """,
                    (status, note, decided_by, approval_request_id),
                )
                cursor.execute(
                    "UPDATE reservations SET approval_status = %s WHERE id = %s;",
                    (status, reservation_id),
                )
                if status == "REFUSED":
                    cursor.execute(
                        """
                        UPDATE availability
                        SET is_available = TRUE
                        WHERE space_id = %s AND date = %s AND start_time = %s AND end_time = %s;
                        """,
                        (space_id, reservation_date, start_time, end_time),
                    )

                return self._get_with_cursor(cursor, approval_request_id)

    @classmethod
    def _get_with_cursor(cls, cursor, approval_request_id: int) -> ApprovalRequest:
        cursor.execute(
            """
                 SELECT ar.id, ar.reservation_id, ar.status, r.customer_name,
                     r.car_number, s.name, r.date, r.start_time, r.end_time,
                     r.party_size, s.hourly_rate,
                   r.created_at, ar.decision_note, ar.decided_at, ar.decided_by
            FROM approval_requests ar
            JOIN reservations r ON r.id = ar.reservation_id
            JOIN spaces s ON s.id = r.space_id
            WHERE ar.id = %s;
            """,
            (approval_request_id,),
        )
        row = cursor.fetchone()
        if row is None:
            raise ApprovalRequestNotFoundError("Approval request was not found.")
        return cls._approval_from_row(row)

    @staticmethod
    def _approval_from_row(row: tuple) -> ApprovalRequest:
        return ApprovalRequest(
            id=row[0],
            reservation_id=row[1],
            status=row[2],
            customer_name=row[3],
            car_number=row[4],
            space_name=row[5],
            date=row[6],
            start_time=row[7],
            end_time=row[8],
            party_size=row[9],
            hourly_rate=row[10],
            created_at=row[11],
            decision_note=row[12],
            decided_at=row[13],
            decided_by=row[14],
        )