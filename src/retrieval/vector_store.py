"""Vector store impl. for retrieving doc chunks based on embeddings."""

from dataclasses import dataclass

import psycopg
from pgvector.psycopg import register_vector


@dataclass
class VectorStore:

    def __init__(self, database_url: str):
        self.database_url = database_url

    def search(self, query_embedding: list[float], top_k: int) -> list[dict]:
        """Search for the top_k most similar doc chunks based on the query embedding."""
        with psycopg.connect(self.database_url) as conn:
            register_vector(conn) 
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT source, content, metadata, embedding <=> %s::vector AS distance
                    FROM doc_chunks
                    ORDER BY distance
                    LIMIT %s;
                    """,
                    (query_embedding, top_k),
                )
                results = cur.fetchall()
                return [
                    {
                        "source": row[0],
                        "content": row[1],
                        "metadata": row[2],
                        "distance": row[3],
                    }
                    for row in results
                ]