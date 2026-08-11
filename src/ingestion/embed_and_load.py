"""Embed static-doc chunks and load them into pgvector.
 
Run with --dry-run to see chunking output only -- no embedding API call,
no DB connection. Worth doing every time you touch the chunker: it's free
to check chunk quality, and it's the cheapest point to catch a bad split
before you pay to embed it.
"""
import argparse
from pathlib import Path

import psycopg
from openai import OpenAI
from pgvector.psycopg import register_vector
from psycopg.types.json import Json
 
from src.config import Settings
from src.embeddings import EmbeddingService

from .chunkers import Chunk, chunk_raw_doc
from .loaders import RawDocument, load_static_docs_from_dir
 
BASE_DIR = Path(__file__).resolve().parents[2]  # .../booking-chatbot
STATIC_DOCS_DIR = BASE_DIR / "data" / "static_docs"

def embed_chunks(chunks: list[Chunk], client: OpenAI, embedding_model: str) -> list[dict]:
    """Embed a list of chunks using the OpenAI API."""
    texts = [chunk.text for chunk in chunks]
    embeddings = EmbeddingService(client, embedding_model).embed_texts(texts)
    return [
        {
            "text": chunk.text,
            "heading": chunk.heading,
            "source": chunk.source,
            "embedding": embedding,
        }
        for chunk, embedding in zip(chunks, embeddings)
    ]

def load_into_db(embedded_chunks: list[dict], conn: psycopg.Connection) -> None:
    """Load embedded chunks into the PostgreSQL database."""
    register_vector(conn)  # Ensure pgvector is registered for this connection
    with conn.cursor() as cur:
        cur.execute("TRUNCATE doc_chunks RESTART IDENTITY CASCADE;")
        for chunk in embedded_chunks:
            cur.execute(
                """
                INSERT INTO doc_chunks (source, content, embedding, metadata)
                VALUES (%s, %s, %s, %s)
                """,
                (chunk["source"], chunk["text"], chunk["embedding"], Json({"heading": chunk["heading"]})),
            )
        conn.commit()

def main() -> None:
    parser = argparse.ArgumentParser(description="Embed static-doc chunks and load them into pgvector.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run without embedding or loading into the database. Just print chunking output.",
    )
    args = parser.parse_args()

    docs = load_static_docs_from_dir(STATIC_DOCS_DIR)
    chunks = [chunk for doc in docs for chunk in chunk_raw_doc(doc)]

    if args.dry_run:
        for chunk in chunks:
            print(chunk)
        return

    settings = Settings.from_env()
    client = settings.create_llm_client()
    embedded_chunks = embed_chunks(chunks, client, settings.embedding_model)

    with psycopg.connect(settings.database_url) as conn:
        load_into_db(embedded_chunks, conn)

if __name__ == "__main__":
    main()