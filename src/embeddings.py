"""Shared embedding operations for indexing and retrieval."""

from __future__ import annotations

from collections.abc import Sequence

from openai import OpenAI


class EmbeddingService:
    """Create vector embeddings through the configured OpenAI-compatible client."""

    def __init__(self, client: OpenAI, model: str) -> None:
        self.client = client
        self.model = model

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed text in input order."""
        if not texts:
            return []

        response = self.client.embeddings.create(model=self.model, input=list(texts))
        return [item.embedding for item in response.data]

    def embed_query(self, query: str) -> list[float]:
        """Embed one non-empty user query for vector retrieval."""
        normalized_query = query.strip()
        if not normalized_query:
            raise ValueError("Query must not be empty.")

        return self.embed_texts([normalized_query])[0]