"""Mapping between approval requests and the conversation threads that own them.

The LangGraph checkpointer stores conversation state under a ``thread_id``, but
the administrator works from approval request IDs. This tiny table is the join
between the two, so the approval UI can resume the exact paused conversation.
"""

from __future__ import annotations

from src.db import get_connection


CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS approval_threads (
    approval_request_id INTEGER PRIMARY KEY REFERENCES approval_requests(id) ON DELETE CASCADE,
    thread_id TEXT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT NOW()
);
"""


class ApprovalThreadRegistry:
    """Persist and look up the conversation thread behind an approval request."""

    def __init__(self, connection_factory=get_connection) -> None:
        self.connection_factory = connection_factory

    def ensure_table(self) -> None:
        with self.connection_factory() as connection:
            with connection.cursor() as cursor:
                cursor.execute(CREATE_TABLE_SQL)

    def link(self, approval_request_id: int, thread_id: str) -> None:
        with self.connection_factory() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO approval_threads (approval_request_id, thread_id)
                    VALUES (%s, %s)
                    ON CONFLICT (approval_request_id)
                    DO UPDATE SET thread_id = EXCLUDED.thread_id;
                    """,
                    (approval_request_id, thread_id),
                )

    def thread_for(self, approval_request_id: int) -> str | None:
        with self.connection_factory() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT thread_id FROM approval_threads WHERE approval_request_id = %s;",
                    (approval_request_id,),
                )
                row = cursor.fetchone()
                return row[0] if row else None


class InMemoryThreadRegistry:
    """Process-local registry used by tests and single-process demonstrations."""

    def __init__(self) -> None:
        self._threads: dict[int, str] = {}

    def ensure_table(self) -> None:
        return None

    def link(self, approval_request_id: int, thread_id: str) -> None:
        self._threads[approval_request_id] = thread_id

    def thread_for(self, approval_request_id: int) -> str | None:
        return self._threads.get(approval_request_id)
