from pathlib import Path
from datetime import date, datetime, time
from decimal import Decimal

import pytest

from src.mcp.file_io import ReservationExportError, append_reservation_record, get_output_file
from src.reservations import ApprovalRequest, ApprovalService


def test_append_reservation_record_writes_pipe_delimited_rows(tmp_path, monkeypatch):
    output_root = tmp_path / "data" / "output"
    monkeypatch.setattr("src.mcp.file_io.OUTPUT_ROOT", output_root)
    monkeypatch.setattr("src.mcp.file_io.DEFAULT_OUTPUT_FILE", output_root / "reservations.txt")

    destination = append_reservation_record(
        customer_name="Avery | Morgan",
        car_number="AB123CD",
        reservation_period="2026-08-12 09:00-11:00",
        approval_time="2026-08-12 09:30:00",
    )
    append_reservation_record(
        customer_name="Jordan Lee",
        car_number="XY987ZT",
        reservation_period="2026-08-13 10:00-12:00",
        approval_time="2026-08-12 10:00:00",
    )

    assert destination.read_text(encoding="utf-8").splitlines() == [
        '"Avery | Morgan"|AB123CD|2026-08-12 09:00-11:00|2026-08-12 09:30:00',
        "Jordan Lee|XY987ZT|2026-08-13 10:00-12:00|2026-08-12 10:00:00",
    ]


def test_output_path_must_stay_under_configured_output_root(tmp_path, monkeypatch):
    output_root = tmp_path / "data" / "output"
    monkeypatch.setattr("src.mcp.file_io.OUTPUT_ROOT", output_root)

    with pytest.raises(ReservationExportError):
        get_output_file(str(tmp_path / "outside.txt"))


def test_approval_service_exports_only_the_approved_record(monkeypatch):
    approval = ApprovalRequest(
        id=31,
        reservation_id=15,
        status="APPROVED",
        customer_name="Avery Morgan",
        car_number="AB123CD",
        space_name="Studio A",
        date=date(2026, 8, 12),
        start_time=time(9),
        end_time=time(11),
        party_size=6,
        hourly_rate=Decimal("45.00"),
        created_at=datetime(2026, 8, 11, 10, 30),
        decision_note="Approved",
        decided_at=datetime(2026, 8, 12, 9, 30),
        decided_by="administrator",
    )

    class FakeExporter:
        def __init__(self):
            self.approvals = []

        def export(self, approved_request):
            self.approvals.append(approved_request)

    exporter = FakeExporter()
    service = ApprovalService(exporter=exporter)
    monkeypatch.setattr(service, "_decide", lambda *_: approval)

    result = service.approve(approval_request_id=31, note="Approved")

    assert result.export_warning is None
    assert exporter.approvals == [approval]