"""Assembly of the end-to-end booking pipeline as a LangGraph state graph.

Graph shape::

    START -> understand ─┬─ question     -> answer_question -> END
                         ├─ smalltalk    -> smalltalk       -> END
                         └─ reservation  -> collect_details ─┬─ incomplete -> END
                                                             └─ complete   -> hold_slot
    hold_slot ─┬─ rejected -> END
               └─ held     -> request_approval  (interrupt: human administrator)
    request_approval -> apply_decision ─┬─ APPROVED -> record_reservation -> notify_customer -> END
                                        └─ REFUSED  -> notify_customer -> END
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from src.graph import nodes
from src.graph.state import BookingState


@dataclass
class BookingGraphDependencies:
    """Collaborators injected into the nodes.

    Everything the graph touches arrives through this object, so tests can swap
    in fakes and the graph itself stays free of construction logic.
    """

    understander: Any
    orchestrator: Any
    reservation_service: Any
    approval_service: Any
    approval_agent: Any
    reservation_writer: Any
    thread_registry: Any = None


def build_booking_graph(
    deps: BookingGraphDependencies,
    checkpointer: BaseCheckpointSaver | None = None,
):
    """Compile the pipeline graph, binding dependencies into every node.

    A checkpointer is mandatory in practice: ``interrupt`` inside
    ``request_approval`` can only pause and resume when the state of the thread
    is persisted, so an in-memory saver is used when none is supplied.
    """
    graph = StateGraph(BookingState)

    for name in (
        "understand",
        "answer_question",
        "smalltalk",
        "collect_details",
        "hold_slot",
        "request_approval",
        "apply_decision",
        "record_reservation",
        "notify_customer",
    ):
        graph.add_node(name, partial(getattr(nodes, name), deps=deps))

    graph.add_edge(START, "understand")
    graph.add_conditional_edges(
        "understand",
        nodes.route_intent,
        {
            "answer_question": "answer_question",
            "smalltalk": "smalltalk",
            "collect_details": "collect_details",
        },
    )
    graph.add_edge("answer_question", END)
    graph.add_edge("smalltalk", END)

    graph.add_conditional_edges(
        "collect_details",
        nodes.route_after_collect,
        {"hold_slot": "hold_slot", "end": END},
    )
    graph.add_conditional_edges(
        "hold_slot",
        nodes.route_after_hold,
        {"request_approval": "request_approval", "end": END},
    )
    graph.add_edge("request_approval", "apply_decision")
    graph.add_conditional_edges(
        "apply_decision",
        nodes.route_after_decision,
        {
            "record_reservation": "record_reservation",
            "notify_customer": "notify_customer",
            "end": END,
        },
    )
    graph.add_edge("record_reservation", "notify_customer")
    graph.add_edge("notify_customer", END)

    return graph.compile(checkpointer=checkpointer or InMemorySaver())
