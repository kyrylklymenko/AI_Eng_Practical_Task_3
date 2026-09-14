"""Shared fixtures and markers for the test suite."""

from __future__ import annotations

import os
import uuid
from datetime import date, time

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "integration: exercises the real PostgreSQL database and MCP server"
    )
    config.addinivalue_line(
        "markers", "live: additionally calls the real OpenRouter models (costs tokens)"
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip live-model tests unless they are explicitly enabled."""
    if os.getenv("RUN_LIVE_TESTS") == "1":
        return
    skip_live = pytest.mark.skip(reason="set RUN_LIVE_TESTS=1 to call the real models")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)


@pytest.fixture(scope="session")
def settings():
    from src.config import Settings

    try:
        return Settings.from_env()
    except ValueError as error:
        pytest.skip(f"Environment is not configured for integration tests: {error}")


@pytest.fixture(scope="session")
def database(settings):
    """Confirm PostgreSQL is reachable, or skip every test that needs it."""
    from src.db import get_connection

    try:
        with get_connection(settings) as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1;")
    except Exception as error:  # noqa: BLE001 - any connection fault means skip
        pytest.skip(f"PostgreSQL is not reachable: {error}")
    return settings


@pytest.fixture
def slot_factory(database):
    """Create disposable availability slots and remove every row they produce."""
    from src.db import get_connection

    created_slots: list[int] = []

    def make(space_name: str = "Studio A", when: date | None = None) -> dict:
        reservation_date = when or date(2030, 1, 1)
        start = time(9)
        end = time(11)
        # A unique start time per slot keeps parallel tests from colliding.
        unique_minutes = len(created_slots)
        start = time(9, unique_minutes % 60)
        end = time(11, unique_minutes % 60)
        with get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT id FROM spaces WHERE name = %s;", (space_name,))
                row = cursor.fetchone()
                if row is None:
                    pytest.skip(f"Seed data is missing the space {space_name!r}.")
                space_id = row[0]
                cursor.execute(
                    """
                    INSERT INTO availability (space_id, date, start_time, end_time, is_available)
                    VALUES (%s, %s, %s, %s, TRUE)
                    ON CONFLICT (space_id, date, start_time, end_time)
                    DO UPDATE SET is_available = TRUE
                    RETURNING id;
                    """,
                    (space_id, reservation_date, start, end),
                )
                slot_id = cursor.fetchone()[0]
        created_slots.append(slot_id)
        return {
            "space_name": space_name,
            "date": reservation_date.isoformat(),
            "start_time": start.isoformat(timespec="minutes"),
            "end_time": end.isoformat(timespec="minutes"),
            "slot_id": slot_id,
        }

    yield make

    with get_connection() as connection:
        with connection.cursor() as cursor:
            for slot_id in created_slots:
                cursor.execute(
                    """
                    SELECT a.space_id, a.date, a.start_time, a.end_time
                    FROM availability a WHERE a.id = %s;
                    """,
                    (slot_id,),
                )
                slot = cursor.fetchone()
                if slot is None:
                    continue
                cursor.execute(
                    """
                    DELETE FROM approval_threads
                    WHERE approval_request_id IN (
                        SELECT ar.id FROM approval_requests ar
                        JOIN reservations r ON r.id = ar.reservation_id
                        WHERE r.space_id = %s AND r.date = %s
                          AND r.start_time = %s AND r.end_time = %s
                    );
                    """,
                    slot,
                )
                cursor.execute(
                    """
                    DELETE FROM approval_requests
                    WHERE reservation_id IN (
                        SELECT id FROM reservations
                        WHERE space_id = %s AND date = %s
                          AND start_time = %s AND end_time = %s
                    );
                    """,
                    slot,
                )
                cursor.execute(
                    """
                    DELETE FROM reservations
                    WHERE space_id = %s AND date = %s
                      AND start_time = %s AND end_time = %s;
                    """,
                    slot,
                )
                cursor.execute("DELETE FROM availability WHERE id = %s;", (slot_id,))


@pytest.fixture
def thread_id() -> str:
    return f"test-{uuid.uuid4().hex[:12]}"
