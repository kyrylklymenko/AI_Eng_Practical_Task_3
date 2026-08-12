"""LangChain agent that assists an administrator with reservation decisions."""

from __future__ import annotations

import json

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI

from src.reservations import ApprovalService
from src.tools import create_approval_tools


ADMIN_SYSTEM_PROMPT = """You are an administrator approval assistant for Harborview Studios.

You must act only on the supplied approval request ID. First inspect the request.
Approve only when the administrator explicitly says approve. Refuse only when the
administrator explicitly says refuse. Do not make autonomous booking decisions.
Use the matching tool after inspection, then report the final status concisely.
"""


class ApprovalAgent:
    """Run a small tool-calling loop for an explicit administrator decision."""

    def __init__(self, model: ChatOpenAI, tools: list[BaseTool]) -> None:
        self.tools = {tool.name: tool for tool in tools}
        self.model = model.bind_tools(tools)

    @classmethod
    def from_settings(cls, settings, approval_service: ApprovalService) -> "ApprovalAgent":
        model = ChatOpenAI(
            model=settings.chat_model,
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
            temperature=0,
        )
        return cls(model=model, tools=create_approval_tools(approval_service))

    def decide(self, approval_request_id: int, decision: str, note: str | None = None) -> str:
        """Ask the agent to inspect and execute an explicit administrator decision."""
        instruction = (
            f"Approval request ID: {approval_request_id}. Administrator decision: {decision}."
        )
        if note:
            instruction += f" Administrator note: {note}"

        messages = [SystemMessage(content=ADMIN_SYSTEM_PROMPT), HumanMessage(content=instruction)]
        for _ in range(4):
            response = self.model.invoke(messages)
            messages.append(response)
            if not response.tool_calls:
                return str(response.content)

            for tool_call in response.tool_calls:
                tool = self.tools[tool_call["name"]]
                result = tool.invoke(tool_call["args"])
                messages.append(
                    ToolMessage(
                        content=json.dumps(result, default=str),
                        tool_call_id=tool_call["id"],
                    )
                )

        raise RuntimeError("Approval agent exceeded its maximum tool-call steps.")