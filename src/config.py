"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import OpenAI


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str
    openrouter_base_url: str
    chat_model: str
    embedding_model: str
    embedding_dim: int
    database_url: str
    app_env: str
    log_level: str
    retrieval_top_k: int
    reservations_output_file: str | None
    graph_checkpoint_db: str
    reservation_writer_mode: str

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()

        database_url = os.getenv("DATABASE_URL")
        if not database_url:
            raise ValueError("DATABASE_URL must be set.")

        embedding_dim = int(os.getenv("EMBEDDING_DIM", "1536"))
        if embedding_dim != 1536:
            raise ValueError(
                "EMBEDDING_DIM must be 1536 because data/sql/schema.sql defines VECTOR(1536)."
            )

        return cls(
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY", ""),
            openrouter_base_url=os.getenv(
                "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
            ),
            chat_model=os.getenv("CHAT_MODEL", "openai/gpt-4o-mini"),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL", "openai/text-embedding-3-small"
            ),
            embedding_dim=embedding_dim,
            database_url=database_url,
            app_env=os.getenv("APP_ENV", "development"),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            retrieval_top_k=int(os.getenv("RETRIEVAL_TOP_K", "4")),
            reservations_output_file=os.getenv("RESERVATIONS_OUTPUT_FILE"),
            graph_checkpoint_db=os.getenv(
                "GRAPH_CHECKPOINT_DB", "data/checkpoints/booking_graph.sqlite"
            ),
            reservation_writer_mode=os.getenv("RESERVATION_WRITER", "mcp"),
        )

    def create_llm_client(self) -> OpenAI:
        """Create an OpenAI-compatible client that sends requests to OpenRouter."""
        if not self.openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY must be set.")

        return OpenAI(
            api_key=self.openrouter_api_key,
            base_url=self.openrouter_base_url,
        )