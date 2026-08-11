"""PostgreSQL connection and database initialization utilities."""

from __future__ import annotations

from pathlib import Path

import psycopg2
from pgvector.psycopg2 import register_vector
from psycopg2.extensions import connection as Connection

from src.config import Settings


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SQL_DIRECTORY = PROJECT_ROOT / "data" / "sql"


def get_connection(settings: Settings | None = None) -> Connection:
    """Open a PostgreSQL connection with pgvector adapters registered."""
    active_settings = settings or Settings.from_env()
    connection = psycopg2.connect(active_settings.database_url)
    register_vector(connection)
    return connection


def initialize_database(settings: Settings | None = None) -> None:
    """Create database objects and load the local development seed data."""
    with get_connection(settings) as connection:
        with connection.cursor() as cursor:
            for filename in ("schema.sql", "seed.sql"):
                cursor.execute((SQL_DIRECTORY / filename).read_text(encoding="utf-8"))


if __name__ == "__main__":
    initialize_database()
    print("Database initialized.")