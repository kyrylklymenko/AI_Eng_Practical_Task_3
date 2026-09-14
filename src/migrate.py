"""Apply the additive SQL migrations in data/sql/migrations in filename order.

``python -m src.db`` recreates the schema from scratch and drops all data. This
module exists for the common case of a course database that was created by an
earlier revision and only needs the new columns and tables.
"""

from __future__ import annotations

from pathlib import Path

from src.db import get_connection


MIGRATIONS_DIRECTORY = Path(__file__).resolve().parent.parent / "data" / "sql" / "migrations"


def apply_migrations() -> list[str]:
    """Run every migration file; each one is written to be safely repeatable."""
    applied: list[str] = []
    with get_connection() as connection:
        with connection.cursor() as cursor:
            for path in sorted(MIGRATIONS_DIRECTORY.glob("*.sql")):
                cursor.execute(path.read_text(encoding="utf-8"))
                applied.append(path.name)
    return applied


if __name__ == "__main__":
    for name in apply_migrations():
        print(f"Applied {name}")
