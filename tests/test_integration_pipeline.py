"""Integration tests for the orchestrated pipeline against real infrastructure.

Scope of "real" here:

* PostgreSQL holds the availability, reservation, approval and thread rows.
* The approval agent drives the genuine ``src/tools.py`` StructuredTools.
* The recording node talks to the FastMCP server in ``src/mcp/file_io.py``
  over stdio, as a real MCP client.

Only the language models are replaced, so the workflow is deterministic and the
suite costs nothing to run. The ``live`` test at the bottom puts the real models
back in and runs only when ``RUN_LIVE_TESTS=1``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from src.agents.approval_agent import ApprovalAgent
from src.graph.builder import BookingGraphDependencies
from src.graph.mcp_writer import MCPReservationWriter
from src.graph.pipeline import BookingPipeline
from src.graph.registry import ApprovalThreadRegistry
from src.graph.understanding import TurnUnderstanding
from src.mcp.file_io import DEFAULT_OUTPUT_FILE
from src.reservations import ApprovalService, ReservationService
from src.tools import create_approval_tools
from tests.fakes import FakeOrchestrator, ScriptedUnderstander, reservation_understanding


pytestmark = pytest.mark.integration


class ToolDrivenApprovalAgent:
    """The administrator agent with its language model replaced by a router.

    It exercises the real StructuredTools and the real ApprovalService, while
    keeping the decision strictly bound to the explicit human verdict - which is
    exactly the invariant the agent's prompt is supposed to enforce.
    """

    def __init__(self, service: ApprovalService) -> None:
        self.tools = {tool.name: tool for tool in create_approval_tools(service)}
        self.transcript: list[dict] = []

    def decide(self, approval_request_id: int, decision: str, note: str | None = None) -> str:
        inspected = self.tools["inspect_pending_approval"].invoke(
            {"approval_request_id": approval_request_id}
        )
        self.transcript.append({"tool": "inspect_pending_approval", "result": inspected})
        tool_name = "approve_reservation" if decision == "approve" else "refuse_reservation"
        result = self.tools[tool_name].invoke(
            {"approval_request_id": approval_request_id, "note": note or ""}
        )
        self.transcript.append({"tool": tool_name, "result": result})
        return f"Request {approval_request_id} is now {result['status']}."


@pytest.fixture
def live_pipeline(database, request):
    """A pipeline on real infrastructure with a scripted understanding step."""
    script = getattr(request, "param", None)
    approval_service = ApprovalService()  # no exporter: the graph node records
    registry = ApprovalThreadRegistry()
    registry.ensure_table()
    writer = MCPReservationWriter()
    agent = ToolDrivenApprovalAgent(approval_service)
    deps = BookingGraphDependencies(
        understander=ScriptedUnderstander(script),
        orchestrator=FakeOrchestrator(),
        reservation_service=ReservationService(),
        approval_service=approval_service,
        approval_agent=agent,
        reservation_writer=writer,
        thread_registry=registry,
    )
    pipeline = BookingPipeline(deps, checkpointer=InMemorySaver())
    try:
        yield pipeline, deps
    finally:
        writer.close()


def _count_records() -> int:
    if not DEFAULT_OUTPUT_FILE.exists():
        return 0
    return len(
        [line for line in DEFAULT_OUTPUT_FILE.read_text(encoding="utf-8").splitlines() if line]
    )


def _approval_row(approval_request_id: int) -> tuple:
    from src.db import get_connection

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT ar.status, r.approval_status, a.is_available
                FROM approval_requests ar
                JOIN reservations r ON r.id = ar.reservation_id
                JOIN availability a
                  ON a.space_id = r.space_id AND a.date = r.date
                 AND a.start_time = r.start_time AND a.end_time = r.end_time
                WHERE ar.id = %s;
                """,
                (approval_request_id,),
            )
            return cursor.fetchone()


def test_approved_booking_traverses_every_stage(live_pipeline, slot_factory, thread_id):
    pipeline, deps = live_pipeline
    slot = slot_factory()
    deps.understander.script = [reservation_understanding(**slot_fields(slot))]
    before = _count_records()

    held = pipeline.send(thread_id, "I would like to book that slot.")

    assert held.status == "awaiting_approval"
    approval_request_id = held.approval_request_id
    assert approval_request_id is not None
    status, reservation_status, is_available = _approval_row(approval_request_id)
    assert (status, reservation_status, is_available) == ("PENDING", "PENDING", False)
    assert ApprovalThreadRegistry().thread_for(approval_request_id) == thread_id

    done = pipeline.decide(thread_id, "approve", note="Integration test approval.")

    assert done.status == "approved"
    assert done.approval_status == "APPROVED"
    assert done.export_warning is None
    assert "Confirmed reservation written" in (done.export_path or "")
    status, reservation_status, is_available = _approval_row(approval_request_id)
    assert (status, reservation_status, is_available) == ("APPROVED", "APPROVED", False)
    assert _count_records() == before + 1

    last_record = DEFAULT_OUTPUT_FILE.read_text(encoding="utf-8").splitlines()[-1]
    assert last_record.startswith("Avery Morgan|AB123CD|")
    assert slot["date"] in last_record
    assert [entry["tool"] for entry in deps.approval_agent.transcript] == [
        "inspect_pending_approval",
        "approve_reservation",
    ]


def test_refused_booking_releases_the_slot_and_writes_nothing(
    live_pipeline, slot_factory, thread_id
):
    pipeline, deps = live_pipeline
    slot = slot_factory()
    deps.understander.script = [reservation_understanding(**slot_fields(slot))]
    before = _count_records()

    held = pipeline.send(thread_id, "Please book that slot.")
    done = pipeline.decide(thread_id, "refuse", note="Maintenance window.")

    assert done.status == "refused"
    status, reservation_status, is_available = _approval_row(held.approval_request_id)
    assert (status, reservation_status, is_available) == ("REFUSED", "REFUSED", True)
    assert _count_records() == before


def test_a_held_slot_cannot_be_held_twice(live_pipeline, slot_factory, thread_id):
    pipeline, deps = live_pipeline
    slot = slot_factory()
    deps.understander.script = [
        reservation_understanding(**slot_fields(slot)),
        reservation_understanding(**slot_fields(slot)),
    ]

    first = pipeline.send(thread_id, "Book it.")
    second = pipeline.send(f"{thread_id}-b", "Book the same one.")

    assert first.status == "awaiting_approval"
    assert second.status == "slot_rejected"
    assert "not available" in second.answer
    assert second.approval_request_id is None


def test_mcp_writer_speaks_the_protocol_and_lists_its_tool():
    """The recording stage really is an MCP client, not a direct function call."""
    import asyncio
    import sys

    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport

    project_root = Path(__file__).resolve().parents[1]

    async def list_tools():
        transport = StdioTransport(
            command=sys.executable, args=["-m", "src.mcp.file_io"], cwd=str(project_root)
        )
        async with Client(transport) as client:
            return await client.list_tools()

    tools = asyncio.run(list_tools())
    names = {tool.name for tool in tools}
    assert "write_confirmed_reservation" in names
    schema = next(t for t in tools if t.name == "write_confirmed_reservation").inputSchema
    assert set(schema["properties"]) == {
        "customer_name",
        "car_number",
        "reservation_period",
        "approval_time",
    }


@pytest.mark.live
def test_full_stack_with_real_models(slot_factory, thread_id, settings):
    """End-to-end run with the real RAG chatbot, LLM understanding and agent."""
    from src.graph.factory import build_pipeline

    pipeline = build_pipeline(settings)
    slot = slot_factory()

    answer = pipeline.send(thread_id, "What is the cancellation policy?")
    assert answer.status == "answered"
    assert answer.answer

    booking_text = (
        f"I am Avery Morgan, avery@example.com, car AB123CD. Please book "
        f"{slot['space_name']} on {slot['date']} from {slot['start_time']} to "
        f"{slot['end_time']} for 6 people."
    )
    held = pipeline.send(thread_id, booking_text)
    assert held.status == "awaiting_approval", json.dumps(held.__dict__, default=str)

    done = pipeline.decide(thread_id, "approve", note="Live end-to-end test.")
    assert done.approval_status == "APPROVED"
    assert done.export_warning is None


def slot_fields(slot: dict) -> dict:
    """Project a created availability slot onto reservation understanding fields."""
    return {
        "space_name": slot["space_name"],
        "date": slot["date"],
        "start_time": slot["start_time"],
        "end_time": slot["end_time"],
    }
