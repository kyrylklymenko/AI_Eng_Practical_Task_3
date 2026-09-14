from functools import lru_cache

from openai import OpenAI

from src.config import Settings
from src.embeddings import EmbeddingService
from src.retrieval.vector_store import VectorStore
from src.chat.orchestrator import ChatOrchestrator
from src.agents.approval_agent import ApprovalAgent
from src.mcp.reservation_export import ConfirmedReservationExporter
from src.graph.factory import build_pipeline
from src.graph.pipeline import BookingPipeline
from src.graph.registry import ApprovalThreadRegistry
from src.reservations import ApprovalService, ReservationService


@lru_cache()
def get_settings() -> Settings:
    return Settings.from_env()

@lru_cache()
def get_llm_client() -> OpenAI:
    return get_settings().create_llm_client()

@lru_cache()
def get_embedding_service() -> EmbeddingService:
    settings = get_settings()
    return EmbeddingService(client=get_llm_client(), model=settings.embedding_model)

@lru_cache()
def get_vector_store() -> VectorStore:
    settings = get_settings()
    return VectorStore(database_url=settings.database_url)

@lru_cache()
def get_orchestrator() -> ChatOrchestrator:
    settings = get_settings()
    return ChatOrchestrator(
        embedding_service=get_embedding_service(),
        vector_store=get_vector_store(),
        client=get_llm_client(),
        chat_model=settings.chat_model,
        retrieval_top_k=settings.retrieval_top_k,
    )


@lru_cache()
def get_reservation_service() -> ReservationService:
    return ReservationService()


@lru_cache()
def get_approval_service() -> ApprovalService:
    return ApprovalService(
        exporter=ConfirmedReservationExporter(get_settings().reservations_output_file)
    )


@lru_cache()
def get_approval_agent() -> ApprovalAgent:
    return ApprovalAgent.from_settings(get_settings(), get_approval_service())


@lru_cache()
def get_pipeline() -> BookingPipeline:
    """Build the LangGraph pipeline once per process."""
    return build_pipeline(get_settings())


@lru_cache()
def get_thread_registry() -> ApprovalThreadRegistry:
    return ApprovalThreadRegistry()
