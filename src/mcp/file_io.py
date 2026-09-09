"""Local FastMCP server for exporting confirmed reservation records."""

from __future__ import annotations

import csv
import os
from pathlib import Path

from fastmcp import FastMCP


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "data" / "output"
DEFAULT_OUTPUT_FILE = OUTPUT_ROOT / "confirmed_reservations.txt"


class ReservationExportError(RuntimeError):
    """Raised when a confirmed reservation cannot be exported safely."""


def get_output_file(configured_path: str | None = None) -> Path:
    """Resolve an export destination constrained to the project output directory."""
    candidate = Path(configured_path) if configured_path else DEFAULT_OUTPUT_FILE
    resolved_path = candidate.resolve()
    resolved_root = OUTPUT_ROOT.resolve()
    if not resolved_path.is_relative_to(resolved_root):
        raise ReservationExportError("Reservation export path must be inside data/output.")
    return resolved_path


def append_reservation_record(
    customer_name: str,
    car_number: str,
    reservation_period: str,
    approval_time: str,
    output_file: str | None = None,
) -> Path:
    """Append one pipe-delimited confirmed reservation record to the configured file."""
    destination = get_output_file(output_file)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("a", encoding="utf-8", newline="") as file_handle:
            csv.writer(file_handle, delimiter="|", lineterminator="\n").writerow(
                [customer_name, car_number, reservation_period, approval_time]
            )
            file_handle.flush()
            os.fsync(file_handle.fileno())
    except OSError as error:
        raise ReservationExportError("Unable to append confirmed reservation record.") from error
    return destination


mcp = FastMCP("Confirmed Reservation File Writer")


@mcp.tool()
def write_confirmed_reservation(
    customer_name: str,
    car_number: str,
    reservation_period: str,
    approval_time: str,
) -> str:
    """Append a confirmed reservation using the configured secure output destination."""
    destination = append_reservation_record(
        customer_name=customer_name,
        car_number=car_number,
        reservation_period=reservation_period,
        approval_time=approval_time,
    )
    return f"Confirmed reservation written to {destination.name}."


if __name__ == "__main__":
    mcp.run()