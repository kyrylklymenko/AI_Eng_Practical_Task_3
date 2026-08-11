"""Application service that coordinates grounded RAG chat responses."""

from __future__ import annotations

from dataclasses import dataclass

from openai import OpenAI
from openai.types.completion_usage import CompletionUsage

from src.embeddings import EmbeddingService
from src.retrieval.vector_store import VectorStore

from .prompts import FALLBACK_RESPONSE, assemble_messages


@dataclass(frozen=True)
class ChatResponse:
	"""An answer and the document chunks used to produce it."""

	answer: str
	usage: CompletionUsage | None
	chunks: list[dict]


class ChatOrchestrator:
	"""Retrieve static knowledge and answer questions using only that context."""

	def __init__(
		self,
		embedding_service: EmbeddingService,
		vector_store: VectorStore,
		client: OpenAI,
		chat_model: str,
		retrieval_top_k: int,
	) -> None:
		self.embedding_service = embedding_service
		self.vector_store = vector_store
		self.client = client
		self.chat_model = chat_model
		self.retrieval_top_k = retrieval_top_k

	def answer(self, question: str) -> ChatResponse:
		"""Answer a question from retrieved static-document chunks only."""
		normalized_question = question.strip()
		if not normalized_question:
			raise ValueError("Question must not be empty.")

		query_embedding = self.embedding_service.embed_query(normalized_question)
		chunks = self.vector_store.search(query_embedding, self.retrieval_top_k)
		if not chunks:
			return ChatResponse(answer=FALLBACK_RESPONSE, usage=None, chunks=[])

		completion = self.client.chat.completions.create(
			model=self.chat_model,
			messages=assemble_messages(normalized_question, chunks),
			temperature=0,
		)
		answer = completion.choices[0].message.content
		return ChatResponse(answer=answer or FALLBACK_RESPONSE, usage=completion.usage, chunks=chunks)

if __name__== "__main__":
    from src.config import Settings

    test_questions = [
        "Cancellation policy explained?",
        "Where do I park?",
		"Do you have wifi?",
    ]

    settings = Settings.from_env()
    llm_client = settings.create_llm_client()
    embedding_service = EmbeddingService(client=llm_client, model=settings.embedding_model)
    vector_store = VectorStore(database_url=settings.database_url)

    orchestrator = ChatOrchestrator(
        embedding_service=embedding_service,
        vector_store=vector_store,
        client=llm_client,
        chat_model=settings.chat_model,
        retrieval_top_k=settings.retrieval_top_k,
    )

    for question in test_questions:
        response = orchestrator.answer(question)
        print(f"Question: {question}")
        print(f"Answer: {response.answer}")
        print(f"Chunks used: {len(response.chunks)}")
        print(f"Prompt tokens: {response.usage.prompt_tokens if response.usage else 'N/A'}")
        print(f"Completion tokens: {response.usage.completion_tokens if response.usage else 'N/A'}")
        print(f"Total tokens: {response.usage.total_tokens if response.usage else 'N/A'}")
        print("-" * 40)