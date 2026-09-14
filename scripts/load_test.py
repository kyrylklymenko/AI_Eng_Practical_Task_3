"""Load tests for each component of the orchestrated booking pipeline.

Four scenarios, matching the four things the pipeline has to do under pressure:

``chat``      interactive dialogue turns through the RAG chatbot node.
``approval``  administrator confirmations resuming paused conversation threads.
``mcp``       confirmed-reservation writes through the MCP server.
``pipeline``  the whole flow per conversation: ask, book, approve, record.

Three stacks decide how much real infrastructure participates:

``fake``  everything in-process. Measures the orchestration itself - graph
          execution, state reducers, checkpointing, locking - with no network
          or disk contention in the numbers.
``db``    real PostgreSQL and a real MCP server subprocess, scripted language
          understanding. This is the default: it is the honest measurement of
          the components the project owns.
``live``  additionally calls the real OpenRouter models. Slow and billable.

Examples::

    python scripts/load_test.py --scenario all --stack fake --requests 200 --concurrency 20
    python scripts/load_test.py --scenario pipeline --stack db --requests 30 --concurrency 6
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import date, time as time_type
from pathlib import Path
from typing import Any, Callable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from src.graph.builder import BookingGraphDependencies  # noqa: E402
from src.graph.mcp_writer import MCPReservationWriter  # noqa: E402
from src.graph.pipeline import BookingPipeline  # noqa: E402
from src.graph.registry import InMemoryThreadRegistry  # noqa: E402
from src.graph.understanding import TurnUnderstanding  # noqa: E402
from tests.fakes import (  # noqa: E402
    FakeApprovalAgent,
    FakeBookingBackend,
    FakeOrchestrator,
    RecordingWriter,
    reservation_understanding,
)


# --------------------------------------------------------------------------- #
# Measurement
# --------------------------------------------------------------------------- #


@dataclass
class ScenarioReport:
    """Latency and throughput of one scenario run."""

    scenario: str
    stack: str
    requests: int
    concurrency: int
    succeeded: int
    failed: int
    wall_seconds: float
    throughput_per_second: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    errors: list[str] = field(default_factory=list)
    checks: dict[str, Any] = field(default_factory=dict)

    def render(self) -> str:
        status = "OK" if self.failed == 0 else f"{self.failed} FAILED"
        return (
            f"{self.scenario:<10} {self.stack:<6} n={self.requests:<5} "
            f"c={self.concurrency:<4} {self.throughput_per_second:>7.2f} req/s  "
            f"p50={self.p50_ms:>8.1f}ms  p95={self.p95_ms:>8.1f}ms  "
            f"p99={self.p99_ms:>8.1f}ms  max={self.max_ms:>8.1f}ms  {status}"
        )


def measure(
    scenario: str,
    stack: str,
    work: Callable[[int], Any],
    requests: int,
    concurrency: int,
) -> ScenarioReport:
    """Run ``work(index)`` ``requests`` times across ``concurrency`` workers."""
    durations: list[float] = []
    errors: list[str] = []
    lock = threading.Lock()

    def one(index: int) -> None:
        started = time.perf_counter()
        try:
            work(index)
        except Exception as error:  # noqa: BLE001 - failures are a measured outcome
            with lock:
                errors.append(f"{type(error).__name__}: {error}")
            return
        finally:
            elapsed = (time.perf_counter() - started) * 1000
            with lock:
                durations.append(elapsed)

    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(one, index) for index in range(requests)]
        for future in as_completed(futures):
            future.result()
    wall = time.perf_counter() - wall_start

    ordered = sorted(durations) or [0.0]
    return ScenarioReport(
        scenario=scenario,
        stack=stack,
        requests=requests,
        concurrency=concurrency,
        succeeded=requests - len(errors),
        failed=len(errors),
        wall_seconds=round(wall, 3),
        throughput_per_second=round(requests / wall, 2) if wall else 0.0,
        p50_ms=round(_percentile(ordered, 0.50), 2),
        p95_ms=round(_percentile(ordered, 0.95), 2),
        p99_ms=round(_percentile(ordered, 0.99), 2),
        max_ms=round(max(ordered), 2),
        errors=sorted(set(errors))[:5],
    )


def _percentile(ordered: list[float], fraction: float) -> float:
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


# --------------------------------------------------------------------------- #
# Stack construction
# --------------------------------------------------------------------------- #


class SlotPool:
    """Hand out availability slots, creating real rows when the DB is in play."""

    def __init__(self, stack: str, count: int, space_name: str = "Event Hall") -> None:
        self.stack = stack
        self.space_name = space_name
        self.slots = [
            {
                "space_name": space_name,
                "date": date(2031, 3, 1).isoformat(),
                "start_time": time_type(8 + index // 60, index % 60).isoformat(timespec="minutes"),
                "end_time": time_type(9 + index // 60, index % 60).isoformat(timespec="minutes"),
            }
            for index in range(count)
        ]
        self._index = 0
        self._lock = threading.Lock()

    def take(self) -> dict:
        """Hand out one unused slot; recycling would fail as already held."""
        with self._lock:
            if self._index >= len(self.slots):
                raise RuntimeError("The slot pool is exhausted for this scenario.")
            slot = self.slots[self._index]
            self._index += 1
            return slot

    def as_keys(self) -> set[tuple]:
        return {
            (
                slot["space_name"],
                date.fromisoformat(slot["date"]),
                time_type.fromisoformat(slot["start_time"]),
                time_type.fromisoformat(slot["end_time"]),
            )
            for slot in self.slots
        }

    def setup(self) -> None:
        if self.stack == "fake":
            return
        from src.db import get_connection

        with get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT id FROM spaces WHERE name = %s;", (self.space_name,))
                space_id = cursor.fetchone()[0]
                for slot in self.slots:
                    cursor.execute(
                        """
                        INSERT INTO availability (space_id, date, start_time, end_time, is_available)
                        VALUES (%s, %s, %s, %s, TRUE)
                        ON CONFLICT (space_id, date, start_time, end_time)
                        DO UPDATE SET is_available = TRUE;
                        """,
                        (space_id, slot["date"], slot["start_time"], slot["end_time"]),
                    )

    def teardown(self) -> None:
        if self.stack == "fake":
            return
        from src.db import get_connection

        reservation_date = self.slots[0]["date"]
        with get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    DELETE FROM approval_threads WHERE approval_request_id IN (
                        SELECT ar.id FROM approval_requests ar
                        JOIN reservations r ON r.id = ar.reservation_id
                        WHERE r.date = %s
                    );
                    """,
                    (reservation_date,),
                )
                cursor.execute(
                    """
                    DELETE FROM approval_requests WHERE reservation_id IN (
                        SELECT id FROM reservations WHERE date = %s
                    );
                    """,
                    (reservation_date,),
                )
                cursor.execute("DELETE FROM reservations WHERE date = %s;", (reservation_date,))
                cursor.execute("DELETE FROM availability WHERE date = %s;", (reservation_date,))


BOOK_PREFIX = "BOOK "


class ScriptlessUnderstander:
    """Understanding without a model, driven by the message text itself.

    LangGraph executes sync nodes on a worker pool, so the driver cannot stash
    the next intent in a thread local. Encoding it in the message keeps every
    concurrent conversation independent with no shared mutable state at all.
    """

    def understand(self, messages) -> TurnUnderstanding:
        text = ""
        for message in reversed(list(messages)):
            if getattr(message, "type", None) == "human":
                text = str(message.content)
                break
        if text.startswith(BOOK_PREFIX):
            return reservation_understanding(**json.loads(text[len(BOOK_PREFIX):]))
        return TurnUnderstanding(intent="question")


def booking_message(slot: dict) -> str:
    """Encode the slot a synthetic customer is asking for."""
    return BOOK_PREFIX + json.dumps(slot)


def build_stack(stack: str, pool: SlotPool):
    """Create a pipeline plus the handles the scenarios need to inspect it."""
    understander = ScriptlessUnderstander()

    if stack == "fake":
        backend = FakeBookingBackend(available=pool.as_keys())
        writer = RecordingWriter()
        deps = BookingGraphDependencies(
            understander=understander,
            orchestrator=FakeOrchestrator(),
            reservation_service=backend,
            approval_service=backend,
            approval_agent=FakeApprovalAgent(backend),
            reservation_writer=writer,
            thread_registry=InMemoryThreadRegistry(),
        )
        return BookingPipeline(deps, checkpointer=InMemorySaver()), deps, writer

    from src.agents.approval_agent import ApprovalAgent
    from src.config import Settings
    from src.graph.factory import build_pipeline
    from src.reservations import ApprovalService, ReservationService
    from tests.test_integration_pipeline import ToolDrivenApprovalAgent

    settings = Settings.from_env()

    if stack == "live":
        pipeline = build_pipeline(settings)
        return pipeline, pipeline.deps, pipeline.deps.reservation_writer

    approval_service = ApprovalService()
    writer = MCPReservationWriter()
    deps = BookingGraphDependencies(
        understander=understander,
        orchestrator=FakeOrchestrator(),
        reservation_service=ReservationService(),
        approval_service=approval_service,
        approval_agent=ToolDrivenApprovalAgent(approval_service),
        reservation_writer=writer,
        thread_registry=InMemoryThreadRegistry(),
    )
    return BookingPipeline(deps, checkpointer=InMemorySaver()), deps, writer


# --------------------------------------------------------------------------- #
# Scenarios
# --------------------------------------------------------------------------- #


def scenario_chat(pipeline, deps, args, pool: SlotPool) -> ScenarioReport:
    """Concurrent interactive dialogue turns handled by the chatbot node."""
    questions = [
        "Where can I park?",
        "What is the cancellation policy?",
        "What are your opening hours?",
        "How does booking work?",
    ]

    def work(index: int) -> None:
        result = pipeline.send(f"load-chat-{index}", questions[index % len(questions)])
        if result.status != "answered" or not result.answer:
            raise RuntimeError(f"Unexpected chat status {result.status!r}")

    return measure("chat", args.stack, work, args.requests, args.concurrency)


def scenario_approval(pipeline, deps, args, pool: SlotPool) -> ScenarioReport:
    """Administrator confirmations resuming already-paused conversations."""
    threads: list[str] = []
    for index in range(args.requests):
        thread_id = f"load-approve-{uuid.uuid4().hex[:10]}"
        result = pipeline.send(thread_id, booking_message(pool.take()))
        if result.status != "awaiting_approval":
            raise RuntimeError(
                f"Setup failed: expected a held slot, got {result.status!r} ({result.answer})"
            )
        threads.append(thread_id)

    def work(index: int) -> None:
        result = pipeline.decide(threads[index], "approve", note="Load test.")
        if result.approval_status != "APPROVED":
            raise RuntimeError(f"Unexpected approval status {result.approval_status!r}")

    report = measure("approval", args.stack, work, args.requests, args.concurrency)
    report.checks = {"threads_prepared": len(threads)}
    return report


def scenario_mcp(pipeline, deps, args, pool: SlotPool) -> ScenarioReport:
    """Confirmed-record writes straight through the MCP writer."""
    writer = deps.reservation_writer
    run_id = uuid.uuid4().hex[:8]

    def work(index: int) -> None:
        writer.write(
            customer_name=f"Load Test {run_id}-{index}",
            car_number=f"LT{index:05d}",
            reservation_period="2031-03-01 08:00-09:00",
            approval_time="2031-03-01 07:59:00",
        )

    report = measure("mcp", args.stack, work, args.requests, args.concurrency)
    report.checks = _verify_records(writer, run_id, args.requests)
    return report


def scenario_pipeline(pipeline, deps, args, pool: SlotPool) -> ScenarioReport:
    """One full conversation per request: book, approve, record."""
    run_id = uuid.uuid4().hex[:8]

    def work(index: int) -> None:
        thread_id = f"load-pipeline-{run_id}-{index}"
        held = pipeline.send(thread_id, booking_message(pool.take()))
        if held.status != "awaiting_approval":
            raise RuntimeError(f"Hold failed: {held.status} ({held.answer})")
        done = pipeline.decide(thread_id, "approve", note="Load test pipeline.")
        if done.approval_status != "APPROVED" or done.export_warning:
            raise RuntimeError(f"Completion failed: {done.status} ({done.export_warning})")

    return measure("pipeline", args.stack, work, args.requests, args.concurrency)


def _verify_records(writer, run_id: str, expected: int) -> dict[str, Any]:
    """Confirm every concurrent write landed as its own intact line."""
    if isinstance(writer, RecordingWriter):
        written = [r for r in writer.records if run_id in r["customer_name"]]
        return {"records_written": len(written), "records_expected": expected}

    from src.mcp.file_io import DEFAULT_OUTPUT_FILE

    if not DEFAULT_OUTPUT_FILE.exists():
        return {"records_written": 0, "records_expected": expected}
    lines = DEFAULT_OUTPUT_FILE.read_text(encoding="utf-8").splitlines()
    matching = [line for line in lines if run_id in line]
    well_formed = [line for line in matching if len(line.split("|")) == 4]
    return {
        "records_written": len(matching),
        "records_expected": expected,
        "well_formed_records": len(well_formed),
    }


SCENARIOS = {
    "chat": scenario_chat,
    "approval": scenario_approval,
    "mcp": scenario_mcp,
    "pipeline": scenario_pipeline,
}


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--scenario", default="all", choices=[*SCENARIOS, "all"], help="Component to load"
    )
    parser.add_argument("--stack", default="db", choices=["fake", "db", "live"])
    parser.add_argument("--requests", type=int, default=50)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--report", type=Path, default=None, help="Write a JSON report here")
    args = parser.parse_args()

    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]

    reports: list[ScenarioReport] = []
    for name in names:
        # Each scenario gets its own slot pool and its own stack, so one
        # scenario can never consume the availability another one needs and the
        # measurements stay independent of run order.
        pool = SlotPool(args.stack, max(args.requests, 1))
        pool.setup()
        pipeline, deps, writer = build_stack(args.stack, pool)
        # Warm the MCP session first: a cold start belongs in neither the
        # latency percentiles nor a real customer's request.
        if hasattr(writer, "warmup"):
            writer.warmup()
        print(f"running {name} ...", flush=True)
        try:
            reports.append(SCENARIOS[name](pipeline, deps, args, pool))
        finally:
            if isinstance(writer, MCPReservationWriter):
                writer.close()
            pool.teardown()

    print()
    print(f"{'scenario':<10} {'stack':<6} {'load':<12} {'throughput':>12}   latency")
    for report in reports:
        print(report.render())
        if report.checks:
            print(f"{'':<10} checks: {json.dumps(report.checks)}")
        for error in report.errors:
            print(f"{'':<10} error:  {error}")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps([asdict(report) for report in reports], indent=2), encoding="utf-8"
        )
        print(f"\nJSON report written to {args.report}")

    return 1 if any(report.failed for report in reports) else 0


if __name__ == "__main__":
    raise SystemExit(main())
