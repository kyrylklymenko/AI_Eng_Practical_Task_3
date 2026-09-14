"""PostgreSQL connection pooling and database initialization utilities."""

from __future__ import annotations

import atexit
import os
import threading
from pathlib import Path

import psycopg2
from pgvector.psycopg2 import register_vector
from psycopg2.pool import ThreadedConnectionPool

from src.config import Settings


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SQL_DIRECTORY = PROJECT_ROOT / "data" / "sql"


class VectorConnection(psycopg2.extensions.connection):
    """A connection that registers the pgvector adapters once, at creation."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        register_vector(self)


_POOLS: dict[str, ThreadedConnectionPool] = {}
_POOL_LOCK = threading.Lock()


def _pool_for(database_url: str) -> ThreadedConnectionPool:
    """Return the process-wide pool for a database URL, creating it on demand.

    Opening a PostgreSQL connection costs hundreds of milliseconds, and a single
    approval touches the database several times. Without a pool that handshake
    dominates the latency of every stage of the pipeline.

    ``DB_POOL_MIN`` matters more than it looks: psycopg2 keeps only ``minconn``
    idle connections and closes every connection returned beyond that, so a low
    minimum silently reopens connections under concurrency. Keep it at or above
    the number of workers that call the database at the same time.
    """
    pool = _POOLS.get(database_url)
    if pool is not None:
        return pool
    with _POOL_LOCK:
        pool = _POOLS.get(database_url)
        if pool is None:
            pool = ThreadedConnectionPool(
                minconn=int(os.getenv("DB_POOL_MIN", "8")),
                maxconn=int(os.getenv("DB_POOL_MAX", "16")),
                dsn=database_url,
                connection_factory=VectorConnection,
            )
            _POOLS[database_url] = pool
    return pool


class PooledConnection:
    """A borrowed connection that returns itself to the pool when released.

    It is a drop-in replacement for a psycopg2 connection used as a context
    manager: the transaction is committed on a clean exit and rolled back on an
    exception, exactly as before, and only the final release differs.
    """

    def __init__(self, pool: ThreadedConnectionPool, connection) -> None:
        self._pool = pool
        self._connection = connection
        self._released = False

    def __getattr__(self, name: str):
        return getattr(self._connection, name)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        if exc_type is None:
            self._connection.commit()
        else:
            self._connection.rollback()
        self.release()
        return False

    def cursor(self, *args, **kwargs):
        return self._connection.cursor(*args, **kwargs)

    def close(self) -> None:
        """Release rather than close, so the socket survives for the next caller."""
        self.release()

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        broken = self._connection.closed
        self._pool.putconn(self._connection, close=bool(broken))


def get_connection(settings: Settings | None = None) -> PooledConnection:
    """Borrow a pooled PostgreSQL connection with pgvector adapters registered."""
    active_settings = settings or Settings.from_env()
    pool = _pool_for(active_settings.database_url)
    return PooledConnection(pool, pool.getconn())


def close_pools() -> None:
    """Close every pooled connection; used at interpreter shutdown and in tests."""
    with _POOL_LOCK:
        for pool in _POOLS.values():
            try:
                pool.closeall()
            except Exception:  # noqa: BLE001 - shutdown must not raise
                pass
        _POOLS.clear()


atexit.register(close_pools)


def initialize_database(settings: Settings | None = None) -> None:
    """Create database objects and load the local development seed data."""
    with get_connection(settings) as connection:
        with connection.cursor() as cursor:
            for filename in ("schema.sql", "seed.sql"):
                cursor.execute((SQL_DIRECTORY / filename).read_text(encoding="utf-8"))


if __name__ == "__main__":
    initialize_database()
    print("Database initialized.")
