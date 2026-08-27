"""Tightly bounded basic MAVLink vehicle control for ArduPilot SITL."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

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


MAV_CMD_NAV_TAKEOFF = 22
MAV_CMD_COMPONENT_ARM_DISARM = 400
MAV_MODE_FLAG_CUSTOM_MODE_ENABLED = 1
MAV_MODE_FLAG_SAFETY_ARMED = 128
TAKEOFF_REACHED_RATIO = 0.9
DEFAULT_CONTROL_TIMEOUT_SECONDS = 30.0


class MissionTimeoutError(TimeoutError):
    """Raised when a requested vehicle state is not confirmed before timeout."""


class UnknownFlightModeError(ValueError):
    """Raised when a requested flight mode is not available in the mode mapping."""


@dataclass(frozen=True)
class BasicFlightResult:
    """Minimal result from the bounded basic flight sequence."""

    target_altitude_m: float
    peak_or_confirmed_altitude_m: float
    landed_and_disarmed: bool


def _deadline(timeout_seconds: float) -> float:
    """Return a monotonic deadline for a bounded wait."""
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be greater than 0.")

    return time.monotonic() + timeout_seconds


def _remaining_seconds(deadline: float, timeout_message: str) -> float:
    """Return time remaining or raise a clear timeout exception."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise MissionTimeoutError(timeout_message)

    return remaining


def _target_system(connection: Any) -> int:
    """Return the MAVLink target system ID from a connection."""
    target_system = getattr(connection, "target_system", None)
    if target_system is None:
        raise RuntimeError("MAVLink connection is missing target_system.")

    return int(target_system)


def _target_component(connection: Any) -> int:
    """Return the MAVLink target component ID from a connection."""
    target_component = getattr(connection, "target_component", None)
    if target_component is None:
        raise RuntimeError("MAVLink connection is missing target_component.")

    return int(target_component)


def _mav_sender(connection: Any) -> Any:
    """Return the connection's MAVLink sender object."""
    mav = getattr(connection, "mav", None)
    if mav is None:
        raise RuntimeError("MAVLink connection is missing mav sender.")

    return mav


def _required_int_attribute(message: Any, attribute_name: str, message_type: str) -> int:
    """Return a required integer MAVLink message attribute."""
    value = getattr(message, attribute_name, None)
    if value is None:
        raise RuntimeError(f"MAVLink {message_type} message missing {attribute_name}.")

    return int(value)


def _recv_match_or_timeout(
    connection: Any,
    message_type: str,
    deadline: float,
    timeout_message: str,
) -> Any:
    """Receive one MAVLink message of the requested type with a bounded timeout."""
    message = connection.recv_match(
        type=message_type,
        blocking=True,
        timeout=_remaining_seconds(deadline, timeout_message),
    )
    if message is None:
        raise MissionTimeoutError(timeout_message)

    return message


def _normalized_mode_mapping(connection: Any) -> Mapping[str, int]:
    """Return an uppercase mode-name to mode-ID mapping from the connection."""
    mode_mapping_method = getattr(connection, "mode_mapping", None)
    if not callable(mode_mapping_method):
        raise RuntimeError("MAVLink connection does not provide mode_mapping().")

    mapping = mode_mapping_method()
    if not mapping:
        raise RuntimeError("MAVLink connection returned an empty mode mapping.")

    return {str(mode_name).upper(): int(mode_id) for mode_name, mode_id in mapping.items()}


def _resolve_mode_id(connection: Any, mode_name: str) -> tuple[str, int]:
    """Resolve a mode name to its numeric ArduPilot custom mode ID."""
    normalized_mode_name = mode_name.upper()
    mapping = _normalized_mode_mapping(connection)
    if normalized_mode_name not in mapping:
        available_modes = ", ".join(sorted(mapping))
        raise UnknownFlightModeError(
            f"Unknown flight mode {mode_name!r}. Available modes: {available_modes}."
        )

    return normalized_mode_name, mapping[normalized_mode_name]


def _heartbeat_custom_mode(heartbeat: Any) -> int:
    """Return the custom_mode field from a HEARTBEAT message."""
    return _required_int_attribute(heartbeat, "custom_mode", "HEARTBEAT")


def _heartbeat_is_armed(heartbeat: Any) -> bool:
    """Return whether a HEARTBEAT indicates the vehicle is armed."""
    base_mode = _required_int_attribute(heartbeat, "base_mode", "HEARTBEAT")
    return bool(base_mode & MAV_MODE_FLAG_SAFETY_ARMED)


def set_mode(
    connection: Any,
    mode_name: str,
    timeout_seconds: float = DEFAULT_CONTROL_TIMEOUT_SECONDS,
) -> None:
    """Request a flight mode and wait until HEARTBEAT confirms that mode."""
    normalized_mode_name, mode_id = _resolve_mode_id(connection, mode_name)
    timeout_message = (
        f"Flight mode {normalized_mode_name} was not confirmed within "
        f"{timeout_seconds:g} seconds."
    )

    _mav_sender(connection).set_mode_send(
        _target_system(connection),
        MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
        mode_id,
    )

    deadline = _deadline(timeout_seconds)
    while True:
        heartbeat = _recv_match_or_timeout(
            connection,
            "HEARTBEAT",
            deadline,
            timeout_message,
        )
        if _heartbeat_custom_mode(heartbeat) == mode_id:
            return


def arm_vehicle(
    connection: Any,
    timeout_seconds: float = DEFAULT_CONTROL_TIMEOUT_SECONDS,
) -> None:
    """Request arming and wait until HEARTBEAT confirms the armed state."""
    timeout_message = f"Vehicle arming was not confirmed within {timeout_seconds:g} seconds."

    _mav_sender(connection).command_long_send(
        _target_system(connection),
        _target_component(connection),
        MAV_CMD_COMPONENT_ARM_DISARM,
        0,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
    )

    deadline = _deadline(timeout_seconds)
    while True:
        heartbeat = _recv_match_or_timeout(
            connection,
            "HEARTBEAT",
            deadline,
            timeout_message,
        )
        if _heartbeat_is_armed(heartbeat):
            return


def takeoff(
    connection: Any,
    target_altitude_m: float,
    timeout_seconds: float = DEFAULT_CONTROL_TIMEOUT_SECONDS,
) -> float:
    """Request takeoff and wait until relative altitude reaches 90% of target."""
    if target_altitude_m <= 0:
        raise ValueError("target_altitude_m must be greater than 0.")

    timeout_message = (
        f"Takeoff altitude {target_altitude_m:g} m was not reached within "
        f"{timeout_seconds:g} seconds."
    )

    _mav_sender(connection).command_long_send(
        _target_system(connection),
        _target_component(connection),
        MAV_CMD_NAV_TAKEOFF,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        target_altitude_m,
    )

    reached_altitude_m = target_altitude_m * TAKEOFF_REACHED_RATIO
    deadline = _deadline(timeout_seconds)
    while True:
        global_position = _recv_match_or_timeout(
            connection,
            "GLOBAL_POSITION_INT",
            deadline,
            timeout_message,
        )
        relative_altitude_m = (
            _required_int_attribute(
                global_position,
                "relative_alt",
                "GLOBAL_POSITION_INT",
            )
            / 1000.0
        )
        if relative_altitude_m >= reached_altitude_m:
            return relative_altitude_m


def land_vehicle(
    connection: Any,
    timeout_seconds: float = DEFAULT_CONTROL_TIMEOUT_SECONDS,
) -> None:
    """Request LAND mode and wait until HEARTBEAT confirms LAND mode."""
    set_mode(connection, "LAND", timeout_seconds)


def wait_until_disarmed(
    connection: Any,
    timeout_seconds: float = DEFAULT_CONTROL_TIMEOUT_SECONDS,
) -> bool:
    """Wait until HEARTBEAT confirms the vehicle is no longer armed."""
    timeout_message = f"Vehicle disarm was not confirmed within {timeout_seconds:g} seconds."
    deadline = _deadline(timeout_seconds)

    while True:
        heartbeat = _recv_match_or_timeout(
            connection,
            "HEARTBEAT",
            deadline,
            timeout_message,
        )
        if not _heartbeat_is_armed(heartbeat):
            return True


def run_basic_flight(
    connection: Any,
    target_altitude_m: float = 3.0,
    timeout_seconds: float = DEFAULT_CONTROL_TIMEOUT_SECONDS,
    *,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> BasicFlightResult:
    """Run the bounded GUIDED -> arm -> takeoff -> LAND -> disarmed sequence."""
    set_mode(connection, "GUIDED", timeout_seconds)
    if progress_callback is not None:
        progress_callback("Mode GUIDED confirmed")

    arm_vehicle(connection, timeout_seconds)
    if progress_callback is not None:
        progress_callback("Armed confirmed")

    confirmed_altitude_m = takeoff(connection, target_altitude_m, timeout_seconds)
    if progress_callback is not None:
        progress_callback(f"Takeoff altitude reached: {confirmed_altitude_m:g} m")

    land_vehicle(connection, timeout_seconds)
    if progress_callback is not None:
        progress_callback("LAND confirmed")

    landed_and_disarmed = wait_until_disarmed(connection, timeout_seconds)
    if progress_callback is not None:
        progress_callback("Disarmed confirmed")

    return BasicFlightResult(
        target_altitude_m=target_altitude_m,
        peak_or_confirmed_altitude_m=confirmed_altitude_m,
        landed_and_disarmed=landed_and_disarmed,
    )


def _build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Run a tightly bounded basic ArduPilot SITL flight sequence."
    )
    parser.add_argument(
        "connection_string",
        nargs="?",
        default=DEFAULT_CONNECTION_STRING,
        help=f"MAVLink connection string. Defaults to {DEFAULT_CONNECTION_STRING}.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually send state-changing MAVLink commands.",
    )
    parser.add_argument(
        "--altitude",
        type=float,
        default=3.0,
        help="Takeoff target altitude in meters. Defaults to 3.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_HEARTBEAT_TIMEOUT_SECONDS,
        help=f"Per-step timeout in seconds. Defaults to {DEFAULT_HEARTBEAT_TIMEOUT_SECONDS:g}.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the CLI with an explicit execution boundary for state-changing commands."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if not args.execute:
        print("No commands sent. Re-run with --execute to run the bounded basic flight.")
        return 0

    if args.altitude <= 0:
        parser.error("--altitude must be greater than 0.")

    connection = open_mavlink_connection(args.connection_string, args.timeout)
    print("Connected")
    result = run_basic_flight(
        connection,
        target_altitude_m=args.altitude,
        timeout_seconds=args.timeout,
        progress_callback=print,
    )
    if result.landed_and_disarmed:
        print("Basic flight completed successfully")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
