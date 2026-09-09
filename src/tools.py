"""LangChain tools used by the administrator approval agent."""

from __future__ import annotations

from langchain_core.tools import StructuredTool

from src.reservations import ApprovalRequest, ApprovalService


def create_approval_tools(service: ApprovalService) -> list[StructuredTool]:
    """Create compact, administrator-safe approval workflow tools."""

    def inspect_pending_approval(approval_request_id: int) -> dict:
        """Return a pending request summary without customer contact information."""
        approval = service.get(approval_request_id)
        return _approval_summary(approval)

    def approve_reservation(approval_request_id: int, note: str = "") -> dict:
        """Approve a pending reservation request."""
        approval = service.approve(approval_request_id, note or None)
        return _approval_summary(approval)

    def refuse_reservation(approval_request_id: int, note: str = "") -> dict:
        """Refuse a pending reservation request and release its held slot."""
        approval = service.refuse(approval_request_id, note or None)
        return _approval_summary(approval)

    return [
        StructuredTool.from_function(inspect_pending_approval),
        StructuredTool.from_function(approve_reservation),
        StructuredTool.from_function(refuse_reservation),
    ]


def _approval_summary(approval: ApprovalRequest) -> dict:
    return {
        "approval_request_id": approval.id,
        "reservation_id": approval.reservation_id,
        "status": approval.status,
        "space_name": approval.space_name,
        "date": approval.date.isoformat(),
        "start_time": approval.start_time.isoformat(),
        "end_time": approval.end_time.isoformat(),
        "party_size": approval.party_size,
        "hourly_rate": float(approval.hourly_rate),
        "decision_note": approval.decision_note,
        "decided_at": approval.decided_at.isoformat() if approval.decided_at else None,
        "decided_by": approval.decided_by,
        "export_warning": approval.export_warning,
    }