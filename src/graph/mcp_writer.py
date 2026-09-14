"""Writers used by the data-recording node of the booking graph.

Two interchangeable implementations satisfy the same protocol:

* ``MCPReservationWriter`` speaks the Model Context Protocol to the local
  FastMCP server in ``src/mcp/file_io.py`` over stdio. This is the real
  integration the pipeline is supposed to demonstrate.
* ``InProcessReservationWriter`` calls the same append function directly. It is
  used by unit tests and by load runs that must not spawn a subprocess.
"""

from __future__ import annotations

import asyncio
import atexit
import sys
import threading
from concurrent.futures import Future
from pathlib import Path
from typing import Protocol

from src.mcp.file_io import ReservationExportError, append_reservation_record


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MCP_TOOL_NAME = "write_confirmed_reservation"


class ReservationWriter(Protocol):
    """Record one confirmed reservation and return a human-readable receipt."""

    def write(
        self,
        customer_name: str,
        car_number: str,
        reservation_period: str,
        approval_time: str,
    ) -> str: ...


class InProcessReservationWriter:
    """Append directly through the shared file-writing function."""

    def __init__(self, output_file: str | None = None) -> None:
        self.output_file = output_file

    def warmup(self) -> bool:
        """Nothing to warm; the contract is shared with the MCP writer."""
        return True

    def write(
        self,
        customer_name: str,
        car_number: str,
        reservation_period: str,
        approval_time: str,
    ) -> str:
        destination = append_reservation_record(
            customer_name=customer_name,
            car_number=car_number,
            reservation_period=reservation_period,
            approval_time=approval_time,
            output_file=self.output_file,
        )
        return f"Confirmed reservation written to {destination.name}."


class _BackgroundLoop:
    """A private asyncio loop so a sync graph node can drive an async client."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run, name="mcp-writer-loop", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def submit(self, coroutine, timeout: float) -> object:
        future: Future = asyncio.run_coroutine_threadsafe(coroutine, self._loop)
        return future.result(timeout=timeout)

    def close(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)


class MCPReservationWriter:
    """Call the FastMCP server's tool over a kept-alive stdio session.

    The MCP session is opened lazily on the first record and reused afterwards,
    because spawning a Python subprocess per reservation would dominate the
    measured latency of the recording stage.
    """

    def __init__(self, timeout: float = 30.0) -> None:
        self.timeout = timeout
        self._lock = threading.Lock()
        self._loop: _BackgroundLoop | None = None
        self._client = None
        # Shut the server subprocess down cleanly even when a caller forgets.
        atexit.register(self.close)

    def _ensure_client(self):
        from fastmcp import Client
        from fastmcp.client.transports import StdioTransport

        if self._loop is None:
            self._loop = _BackgroundLoop()
        if self._client is None:
            transport = StdioTransport(
                command=sys.executable,
                args=["-m", "src.mcp.file_io"],
                cwd=str(PROJECT_ROOT),
                keep_alive=True,
            )
            client = Client(transport)
            self._loop.submit(client.__aenter__(), timeout=self.timeout)
            self._client = client
        return self._client

    def write(
        self,
        customer_name: str,
        car_number: str,
        reservation_period: str,
        approval_time: str,
    ) -> str:
        arguments = {
            "customer_name": customer_name,
            "car_number": car_number,
            "reservation_period": reservation_period,
            "approval_time": approval_time,
        }
        with self._lock:
            try:
                client = self._ensure_client()
                result = self._loop.submit(  # type: ignore[union-attr]
                    client.call_tool(MCP_TOOL_NAME, arguments), timeout=self.timeout
                )
            except Exception as error:  # noqa: BLE001 - surfaced as a domain error
                self._reset()
                raise ReservationExportError(
                    "MCP reservation writer call failed."
                ) from error
        return _receipt_text(result)

    def warmup(self) -> bool:
        """Open the MCP session ahead of time.

        Spawning the server and completing the MCP handshake costs seconds. Done
        lazily it lands entirely on the first customer whose reservation is
        approved, so the application warms the session at start-up instead.
        """
        with self._lock:
            try:
                client = self._ensure_client()
                self._loop.submit(client.ping(), timeout=self.timeout)  # type: ignore[union-attr]
            except Exception:  # noqa: BLE001 - warming is best effort
                self._reset()
                return False
        return True

    def _reset(self) -> None:
        """Drop a broken session so the next call reconnects from scratch."""
        client, self._client = self._client, None
        if client is None or self._loop is None:
            return
        try:
            self._loop.submit(client.__aexit__(None, None, None), timeout=5)
        except Exception:  # noqa: BLE001 - teardown must never mask the cause
            pass

    def close(self) -> None:
        with self._lock:
            self._reset()
            if self._loop is not None:
                self._loop.close()
                self._loop = None


def _receipt_text(result: object) -> str:
    """Read the tool's text output across FastMCP result shapes."""
    data = getattr(result, "data", None)
    if isinstance(data, str) and data:
        return data
    content = getattr(result, "content", None) or []
    for block in content:
        text = getattr(block, "text", None)
        if isinstance(text, str) and text:
            return text
    return str(result)


def build_reservation_writer(
    mode: str = "mcp", output_file: str | None = None
) -> ReservationWriter:
    """Select a writer implementation by configuration name."""
    if mode == "inprocess":
        return InProcessReservationWriter(output_file)
    if mode == "mcp":
        return MCPReservationWriter()
    raise ValueError(f"Unknown reservation writer mode: {mode!r}")
