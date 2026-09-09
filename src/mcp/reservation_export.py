"""Domain adapter that exports only confirmed reservations through the MCP writer."""

from __future__ import annotations

from src.mcp.file_io import ReservationExportError, append_reservation_record
from src.reservations import ApprovalRequest


class ConfirmedReservationExporter:
    """Write the required record format after a reservation is approved."""

    def __init__(self, output_file: str | None = None) -> None:
        self.output_file = output_file

    def export(self, approval: ApprovalRequest) -> None:
        if approval.status != "APPROVED" or approval.decided_at is None:
            raise ReservationExportError("Only approved reservations can be exported.")

        reservation_period = (
            f"{approval.date.isoformat()} "
            f"{approval.start_time.isoformat(timespec='minutes')}-"
            f"{approval.end_time.isoformat(timespec='minutes')}"
        )
        append_reservation_record(
            customer_name=approval.customer_name,
            car_number=approval.car_number,
            reservation_period=reservation_period,
            approval_time=approval.decided_at.isoformat(sep=" ", timespec="seconds"),
            output_file=self.output_file,
        )