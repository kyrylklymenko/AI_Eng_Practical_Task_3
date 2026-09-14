"""Interactive command-line demonstration of the orchestrated pipeline.

Run the customer side and the administrator side in one terminal::

    python -m src.graph

Type a question or a booking request. When the graph pauses for approval, the
prompt switches to the administrator, who types ``approve`` or ``refuse``.
"""

from __future__ import annotations

import sys
import uuid

from src.config import Settings
from src.graph.factory import build_pipeline
from src.graph.pipeline import TurnResult


def _show(result: TurnResult) -> None:
    print(f"\nassistant> {result.answer}")
    if result.citations:
        sources = ", ".join(
            f"{c['source']}" + (f" ({c['heading']})" if c.get("heading") else "")
            for c in result.citations
        )
        print(f"           sources: {sources}")
    if result.status == "needs_details":
        print(f"           still missing: {', '.join(result.missing_fields)}")
    if result.export_path:
        print(f"           recorded via MCP: {result.export_path}")
    if result.export_warning:
        print(f"           warning: {result.export_warning}")


def main() -> int:
    settings = Settings.from_env()
    print("Building the pipeline (database pool, MCP server, models) ...")
    pipeline = build_pipeline(settings)
    thread_id = f"cli-{uuid.uuid4().hex[:8]}"
    print(f"Conversation thread: {thread_id}. Type 'quit' to exit.\n")

    while True:
        pending = pipeline.pending_interrupt(thread_id)
        if pending is not None:
            print(
                f"\n--- ADMINISTRATOR ---\n"
                f"Request #{pending['approval_request_id']}: {pending['customer_name']}, "
                f"car {pending['car_number']}, {pending['space_name']} on "
                f"{pending['date']} {pending['start_time']}-{pending['end_time']} "
                f"for {pending['party_size']} people."
            )
            verdict = input("approve/refuse> ").strip().lower()
            if verdict in {"quit", "exit"}:
                return 0
            if verdict not in {"approve", "refuse"}:
                print("Please type 'approve' or 'refuse'.")
                continue
            note = input("note (optional)> ").strip() or None
            _show(pipeline.decide(thread_id, verdict, note))
            continue

        try:
            message = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if message.lower() in {"quit", "exit"}:
            return 0
        if not message:
            continue
        _show(pipeline.send(thread_id, message))


if __name__ == "__main__":
    sys.exit(main())
