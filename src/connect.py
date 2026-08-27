"""Safe MAVLink heartbeat connection check for an already-running SITL instance."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any, Optional, Sequence


DEFAULT_CONNECTION_STRING = "udpin:127.0.0.1:14550"
DEFAULT_HEARTBEAT_TIMEOUT_SECONDS = 10.0


class HeartbeatTimeoutError(TimeoutError):
    """Raised when no MAVLink heartbeat is received before the timeout."""


@dataclass(frozen=True)
class ConnectionMetadata:
    """Useful metadata from a successful MAVLink heartbeat connection."""

    connection_string: str
    target_system: int
    target_component: int


def _load_mavutil() -> Any:
    """Import pymavlink's mavutil module when a real connection is needed."""
    try:
        from pymavlink import mavutil
    except ImportError as exc:
        raise RuntimeError(
            "pymavlink is required to connect to MAVLink. Install pymavlink and try again."
        ) from exc

    return mavutil


def _wait_for_heartbeat(connection: Any, connection_string: str, timeout_seconds: float) -> Any:
    """Wait for one MAVLink heartbeat or raise a clear timeout error."""
    heartbeat = connection.wait_heartbeat(timeout=timeout_seconds)
    if heartbeat is None:
        raise HeartbeatTimeoutError(
            f"No MAVLink heartbeat received from {connection_string!r} "
            f"within {timeout_seconds:g} seconds."
        )

    return heartbeat


def open_mavlink_connection(
    connection_string: str = DEFAULT_CONNECTION_STRING,
    timeout_seconds: float = DEFAULT_HEARTBEAT_TIMEOUT_SECONDS,
    *,
    mavutil_module: Optional[Any] = None,
) -> Any:
    """Open a MAVLink connection and verify that a heartbeat is available.

    This is read-only: it only opens the connection and waits for one heartbeat.
    """
    mavutil = mavutil_module if mavutil_module is not None else _load_mavutil()
    connection = mavutil.mavlink_connection(connection_string)
    _wait_for_heartbeat(connection, connection_string, timeout_seconds)
    return connection


def _message_source_id(message: Any, method_name: str) -> Optional[int]:
    """Return a MAVLink message source identifier when available."""
    method = getattr(message, method_name, None)
    if method is None:
        return None

    value = method()
    return int(value) if value is not None else None


def connect_to_mavlink(
    connection_string: str = DEFAULT_CONNECTION_STRING,
    timeout_seconds: float = DEFAULT_HEARTBEAT_TIMEOUT_SECONDS,
    *,
    mavutil_module: Optional[Any] = None,
) -> ConnectionMetadata:
    """Connect to MAVLink and wait for one heartbeat without changing vehicle state.

    This function only opens a MAVLink connection and waits for a heartbeat. It does
    not arm, change modes, upload missions, or send any vehicle-state-changing
    commands.
    """
    mavutil = mavutil_module if mavutil_module is not None else _load_mavutil()
    connection = mavutil.mavlink_connection(connection_string)
    heartbeat = _wait_for_heartbeat(connection, connection_string, timeout_seconds)

    target_system = getattr(connection, "target_system", None)
    target_component = getattr(connection, "target_component", None)

    if target_system is None:
        target_system = _message_source_id(heartbeat, "get_srcSystem")
    if target_component is None:
        target_component = _message_source_id(heartbeat, "get_srcComponent")

    if target_system is None or target_component is None:
        raise RuntimeError("Received MAVLink heartbeat but could not determine target IDs.")

    return ConnectionMetadata(
        connection_string=connection_string,
        target_system=int(target_system),
        target_component=int(target_component),
    )


def _build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(description="Verify a MAVLink heartbeat is available.")
    parser.add_argument(
        "connection_string",
        nargs="?",
        default=DEFAULT_CONNECTION_STRING,
        help=f"MAVLink connection string. Defaults to {DEFAULT_CONNECTION_STRING}.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_HEARTBEAT_TIMEOUT_SECONDS,
        help=f"Heartbeat timeout in seconds. Defaults to {DEFAULT_HEARTBEAT_TIMEOUT_SECONDS:g}.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the MAVLink heartbeat connection check from the command line."""
    args = _build_parser().parse_args(argv)
    metadata = connect_to_mavlink(args.connection_string, args.timeout)
    print(
        f"Connected to MAVLink system {metadata.target_system} "
        f"component {metadata.target_component}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
