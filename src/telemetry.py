"""Read-only MAVLink vehicle-state telemetry snapshot."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

try:
    from src.connect import (
        DEFAULT_CONNECTION_STRING,
        DEFAULT_HEARTBEAT_TIMEOUT_SECONDS,
        open_mavlink_connection,
    )
except ModuleNotFoundError:
    from connect import (  # type: ignore[no-redef]
        DEFAULT_CONNECTION_STRING,
        DEFAULT_HEARTBEAT_TIMEOUT_SECONDS,
        open_mavlink_connection,
    )


MAV_MODE_FLAG_SAFETY_ARMED = 128


class TelemetryTimeoutError(TimeoutError):
    """Raised when a required MAVLink telemetry message is not received in time."""


@dataclass(frozen=True)
class VehicleState:
    """Basic read-only vehicle state derived from MAVLink telemetry."""

    armed: bool
    mode: str
    relative_altitude_m: float
    gps_fix_type: int
    satellites_visible: int
    climb_rate_mps: Optional[float] = None
    latitude_deg: Optional[float] = None
    longitude_deg: Optional[float] = None
    current_mission_sequence: Optional[int] = None


def _wait_for_message(connection: Any, message_type: str, timeout_seconds: float) -> Any:
    """Wait for a MAVLink message by type using a bounded timeout."""
    message = connection.recv_match(type=message_type, blocking=True, timeout=timeout_seconds)
    if message is None:
        raise TelemetryTimeoutError(
            f"Timed out waiting for required MAVLink {message_type} message."
        )

    return message


def _required_int_attribute(message: Any, attribute_name: str, message_type: str) -> int:
    """Return a required integer MAVLink message attribute."""
    value = getattr(message, attribute_name, None)
    if value is None:
        raise RuntimeError(f"MAVLink {message_type} message missing {attribute_name}.")

    return int(value)


def _optional_int_attribute(message: Any, attribute_name: str) -> Optional[int]:
    """Return an optional integer MAVLink message attribute."""
    value = getattr(message, attribute_name, None)
    return int(value) if value is not None else None


def _climb_rate_mps_from_vz(vz_cm_s: Optional[int]) -> Optional[float]:
    """Convert MAVLink GLOBAL_POSITION_INT.vz to climb rate, positive upward."""
    if vz_cm_s is None:
        return None

    return -float(vz_cm_s) / 100.0


def _mode_from_connection_mapping(connection: Any, custom_mode: int) -> Optional[str]:
    """Decode a mode using pymavlink's connection mode mapping when available."""
    mode_mapping_method = getattr(connection, "mode_mapping", None)
    if not callable(mode_mapping_method):
        return None

    mapping: Optional[Mapping[str, int]] = mode_mapping_method()
    if mapping is None:
        return None

    for mode_name, mode_value in mapping.items():
        if int(mode_value) == custom_mode:
            return str(mode_name)

    return None


def _mode_from_pymavlink(heartbeat: Any) -> Optional[str]:
    """Decode a mode from a HEARTBEAT using pymavlink when available."""
    try:
        from pymavlink import mavutil
    except ImportError:
        return None

    mode = mavutil.mode_string_v10(heartbeat)
    return mode if mode and mode != "UNKNOWN" else None


def _decode_mode(connection: Any, heartbeat: Any) -> str:
    """Decode the human-readable ArduPilot flight mode from a HEARTBEAT."""
    custom_mode = _required_int_attribute(heartbeat, "custom_mode", "HEARTBEAT")

    mode = _mode_from_connection_mapping(connection, custom_mode)
    if mode is not None:
        return mode

    mode = _mode_from_pymavlink(heartbeat)
    if mode is not None:
        return mode

    raise RuntimeError(
        f"Could not decode flight mode from MAVLink HEARTBEAT custom_mode {custom_mode}."
    )


def read_vehicle_state(
    connection: Any,
    timeout_seconds: float = DEFAULT_HEARTBEAT_TIMEOUT_SECONDS,
) -> VehicleState:
    """Read a deterministic, read-only snapshot of basic vehicle state."""
    heartbeat = _wait_for_message(connection, "HEARTBEAT", timeout_seconds)
    global_position = _wait_for_message(connection, "GLOBAL_POSITION_INT", timeout_seconds)
    gps_raw = _wait_for_message(connection, "GPS_RAW_INT", timeout_seconds)

    base_mode = _required_int_attribute(heartbeat, "base_mode", "HEARTBEAT")
    relative_altitude_mm = _required_int_attribute(
        global_position,
        "relative_alt",
        "GLOBAL_POSITION_INT",
    )
    latitude = _optional_int_attribute(global_position, "lat")
    longitude = _optional_int_attribute(global_position, "lon")

    return VehicleState(
        armed=bool(base_mode & MAV_MODE_FLAG_SAFETY_ARMED),
        mode=_decode_mode(connection, heartbeat),
        relative_altitude_m=relative_altitude_mm / 1000.0,
        gps_fix_type=_required_int_attribute(gps_raw, "fix_type", "GPS_RAW_INT"),
        satellites_visible=_required_int_attribute(
            gps_raw,
            "satellites_visible",
            "GPS_RAW_INT",
        ),
        climb_rate_mps=_climb_rate_mps_from_vz(
            _optional_int_attribute(global_position, "vz")
        ),
        latitude_deg=latitude / 10000000.0 if latitude is not None else None,
        longitude_deg=longitude / 10000000.0 if longitude is not None else None,
    )


def _build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(description="Print a read-only MAVLink telemetry snapshot.")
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
        help=f"Per-message timeout in seconds. Defaults to {DEFAULT_HEARTBEAT_TIMEOUT_SECONDS:g}.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Connect to MAVLink and print a concise read-only vehicle-state snapshot."""
    args = _build_parser().parse_args(argv)
    connection = open_mavlink_connection(args.connection_string, args.timeout)
    state = read_vehicle_state(connection, args.timeout)

    print(f"Mode: {state.mode}")
    print(f"Armed: {state.armed}")
    print(f"Relative altitude: {state.relative_altitude_m:g} m")
    print(f"GPS fix: {state.gps_fix_type}")
    print(f"Satellites: {state.satellites_visible}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
