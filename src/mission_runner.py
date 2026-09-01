"""Tightly bounded basic MAVLink vehicle control for ArduPilot SITL."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Optional, Sequence

DEFAULT_MISSION_COMPLETION_TIMEOUT_SECONDS = 60.0
TERMINAL_LANDING_ALTITUDE_THRESHOLD_M = 0.5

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

try:
    from src.fault_injection import (
        GpsOutageResult,
        inject_degraded_gps_recovery,
        inject_gps_outage,
        inject_repeated_gps_outage,
    )
except ModuleNotFoundError:
    from fault_injection import (  # type: ignore[no-redef]
        GpsOutageResult,
        inject_degraded_gps_recovery,
        inject_gps_outage,
        inject_repeated_gps_outage,
    )

try:
    from src.metrics import evaluate_req_nav_001
except ModuleNotFoundError:
    from metrics import evaluate_req_nav_001  # type: ignore[no-redef]

try:
    from src.triggers import (
        DEFAULT_TRIGGER_TIMEOUT_SECONDS,
        MissionSequenceTrigger,
        FlightPhaseTrigger,
        BetweenWaypointsTrigger,
        WaypointTransitionTrigger,
        TriggerObservation,
        wait_for_trigger,
    )
except ModuleNotFoundError:
    from triggers import (  # type: ignore[no-redef]
        DEFAULT_TRIGGER_TIMEOUT_SECONDS,
        MissionSequenceTrigger,
        FlightPhaseTrigger,
        BetweenWaypointsTrigger,
        WaypointTransitionTrigger,
        TriggerObservation,
        wait_for_trigger,
    )

try:
    from src.scenario import (
        ScenarioValidationError,
        execute_scenario,
        load_scenario,
    )
except ModuleNotFoundError:
    from scenario import (  # type: ignore[no-redef]
        ScenarioValidationError,
        execute_scenario,
        load_scenario,
    )


MAV_CMD_NAV_WAYPOINT = 16
MAV_CMD_NAV_RETURN_TO_LAUNCH = 20
MAV_CMD_NAV_TAKEOFF = 22
MAV_CMD_COMPONENT_ARM_DISARM = 400
MAV_MISSION_ACCEPTED = 0
MAV_MODE_FLAG_CUSTOM_MODE_ENABLED = 1
MAV_MODE_FLAG_SAFETY_ARMED = 128
TAKEOFF_REACHED_RATIO = 0.9
DEFAULT_CONTROL_TIMEOUT_SECONDS = 30.0
DEFAULT_AUTO_MISSION_PATH = "scenarios/basic_auto_mission.waypoints"


class MissionTimeoutError(TimeoutError):
    """Raised when a requested vehicle state is not confirmed before timeout."""


class UnknownFlightModeError(ValueError):
    """Raised when a requested flight mode is not available in the mode mapping."""


class MissionFileError(ValueError):
    """Raised when a QGC WPL mission file is malformed."""


class MissionUploadError(RuntimeError):
    """Raised when MAVLink mission upload fails or is rejected."""


class MissionProgressError(RuntimeError):
    """Raised when AUTO mission progress telemetry does not satisfy requirements."""


@dataclass(frozen=True)
class MissionItem:
    """One parsed QGroundControl WPL 110 mission item."""

    sequence: int
    current: int
    frame: int
    command: int
    param1: float
    param2: float
    param3: float
    param4: float
    x: float
    y: float
    z: float
    autocontinue: int


@dataclass(frozen=True)
class BasicFlightResult:
    """Minimal result from the bounded basic flight sequence."""

    target_altitude_m: float
    peak_or_confirmed_altitude_m: float
    landed_and_disarmed: bool


@dataclass(frozen=True)
class AutoMissionResult:
    """Minimal result from a bounded AUTO mission execution."""

    mission_item_count: int
    reached_sequences: tuple[int, ...]
    final_sequence: int
    completed: bool
    landed_and_disarmed: bool


@dataclass(frozen=True)
class RecoveryProgressEvidence:
    """Immutable local evidence of post-recovery operational continuation."""

    trigger_type: Optional[str]
    flight_phase: Optional[str]
    trigger_altitude_m: Optional[float]
    minimum_post_recovery_altitude_m: Optional[float]
    maximum_post_recovery_altitude_m: Optional[float]
    post_recovery_sequences: tuple[int, ...]
    landed_observed: bool
    disarmed_observed: bool


@dataclass(frozen=True)
class AutoMissionGpsOutageResult:
    """Minimal observation result from an AUTO mission with controlled GPS outage."""

    mission_item_count: int
    outage_result: Any
    outage_trigger_sequence: int
    trigger_observation: Optional[TriggerObservation]
    recovery_progress_evidence: RecoveryProgressEvidence
    mode_after_recovery: Optional[str]
    remained_armed_during_outage: Optional[bool]
    mission_progress_after_recovery: tuple[int, ...]
    final_sequence_observed: int
    eventually_disarmed: bool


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


def _message_type(message: Any) -> Optional[str]:
    """Return the MAVLink message type when available."""
    get_type = getattr(message, "get_type", None)
    if callable(get_type):
        return str(get_type())

    message_type = getattr(message, "message_type", None)
    return str(message_type) if message_type is not None else None


def _message_sequence(message: Any) -> int:
    """Return a mission sequence number from a MAVLink message."""
    sequence = getattr(message, "seq", None)
    if sequence is None:
        raise RuntimeError("MAVLink mission message missing seq.")

    return int(sequence)


def _parse_qgc_wpl_mission(mission_path: str | Path) -> list[MissionItem]:
    """Parse a QGroundControl WPL 110 mission file."""
    path = Path(mission_path)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise MissionFileError(f"Could not read mission file {path}: {exc}") from exc

    if not lines or lines[0].strip() != "QGC WPL 110":
        raise MissionFileError("Mission file must start with QGC WPL 110 header.")

    items: list[MissionItem] = []
    for line_number, raw_line in enumerate(lines[1:], start=2):
        line = raw_line.strip()
        if not line:
            continue

        fields = line.split()
        if len(fields) != 12:
            raise MissionFileError(
                f"Malformed mission item on line {line_number}: expected 12 fields."
            )

        try:
            item = MissionItem(
                sequence=int(fields[0]),
                current=int(fields[1]),
                frame=int(fields[2]),
                command=int(fields[3]),
                param1=float(fields[4]),
                param2=float(fields[5]),
                param3=float(fields[6]),
                param4=float(fields[7]),
                x=float(fields[8]),
                y=float(fields[9]),
                z=float(fields[10]),
                autocontinue=int(fields[11]),
            )
        except ValueError as exc:
            raise MissionFileError(
                f"Malformed numeric value in mission item on line {line_number}."
            ) from exc

        if item.sequence != len(items):
            raise MissionFileError(
                f"Mission item sequence {item.sequence} on line {line_number} "
                f"does not match expected sequence {len(items)}."
            )

        items.append(item)

    if not items:
        raise MissionFileError("Mission file does not contain any mission items.")

    return items


def _send_requested_mission_item(connection: Any, item: MissionItem, use_int: bool) -> None:
    """Send one mission item using the request type selected by the vehicle."""
    mav = _mav_sender(connection)
    if use_int:
        mav.mission_item_int_send(
            _target_system(connection),
            _target_component(connection),
            item.sequence,
            item.frame,
            item.command,
            item.current,
            item.autocontinue,
            item.param1,
            item.param2,
            item.param3,
            item.param4,
            int(round(item.x * 10000000)),
            int(round(item.y * 10000000)),
            item.z,
        )
        return

    mav.mission_item_send(
        _target_system(connection),
        _target_component(connection),
        item.sequence,
        item.frame,
        item.command,
        item.current,
        item.autocontinue,
        item.param1,
        item.param2,
        item.param3,
        item.param4,
        item.x,
        item.y,
        item.z,
    )


def upload_mission(
    connection: Any,
    mission_path: str | Path,
    timeout_seconds: float = DEFAULT_CONTROL_TIMEOUT_SECONDS,
) -> int:
    """Upload a QGC WPL 110 mission and verify MAVLink acknowledgements."""
    mission_items = _parse_qgc_wpl_mission(mission_path)

    mav = _mav_sender(connection)
    target_system = _target_system(connection)
    target_component = _target_component(connection)

    # ---------------------------------------------------------
    # Phase 1: clear the existing mission and verify completion.
    # ---------------------------------------------------------
    clear_timeout_message = (
        f"Mission clear did not complete within {timeout_seconds:g} seconds."
    )
    clear_deadline = _deadline(timeout_seconds)

    mav.mission_clear_all_send(target_system, target_component)

    clear_ack = connection.recv_match(
        type="MISSION_ACK",
        blocking=True,
        timeout=_remaining_seconds(clear_deadline, clear_timeout_message),
    )

    if clear_ack is None:
        raise MissionTimeoutError(clear_timeout_message)

    clear_result = int(getattr(clear_ack, "type", -1))
    if clear_result != MAV_MISSION_ACCEPTED:
        raise MissionUploadError(
            f"Mission clear was rejected with MISSION_ACK type {clear_result}."
        )

    # ---------------------------------------------------------
    # Phase 2: begin a new mission upload transaction.
    # ---------------------------------------------------------
    upload_timeout_message = (
        f"Mission upload did not complete within {timeout_seconds:g} seconds."
    )
    upload_deadline = _deadline(timeout_seconds)

    mav.mission_count_send(
        target_system,
        target_component,
        len(mission_items),
    )

    expected_sequence = 0

    while True:
        message = connection.recv_match(
            type=["MISSION_REQUEST_INT", "MISSION_REQUEST", "MISSION_ACK"],
            blocking=True,
            timeout=_remaining_seconds(upload_deadline, upload_timeout_message),
        )

        if message is None:
            raise MissionTimeoutError(upload_timeout_message)

        message_type = _message_type(message)

        if message_type == "MISSION_ACK":
            # MAVLink MISSION_ACK status field is named "type", not "result".
            ack_type = int(getattr(message, "type", -1))

            if ack_type != MAV_MISSION_ACCEPTED:
                raise MissionUploadError(
                    f"Mission upload was rejected with MISSION_ACK type {ack_type}."
                )

            if expected_sequence != len(mission_items):
                raise MissionUploadError(
                    "Mission upload was acknowledged before all mission items "
                    "were requested."
                )

            return len(mission_items)

        if message_type not in {"MISSION_REQUEST_INT", "MISSION_REQUEST"}:
            raise MissionUploadError(
                f"Unexpected MAVLink message during mission upload: {message_type}."
            )

        requested_sequence = _message_sequence(message)

        if requested_sequence != expected_sequence:
            raise MissionUploadError(
                f"Unexpected mission request sequence {requested_sequence}; "
                f"expected {expected_sequence}."
            )

        _send_requested_mission_item(
            connection,
            mission_items[requested_sequence],
            use_int=message_type == "MISSION_REQUEST_INT",
        )

        expected_sequence += 1


def _wait_for_auto_mission_progress(
    connection: Any,
    mission_item_count: int,
    timeout_seconds: float,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> tuple[int, ...]:
    """Verify AUTO mission progress from mission telemetry."""
    if mission_item_count <= 1:
        raise MissionProgressError("AUTO mission requires more than one mission item.")

    final_sequence = mission_item_count - 1
    timeout_message = (
        f"AUTO mission did not progress to final mission item {final_sequence} "
        f"within {timeout_seconds:g} seconds."
    )
    deadline = _deadline(timeout_seconds)
    reached_sequences: list[int] = []
    announced_current_sequences: set[int] = set()
    advanced_beyond_takeoff = False
    waypoint_reached = False
    final_progress_seen = False

    while not final_progress_seen:
        message = connection.recv_match(
            type=["MISSION_CURRENT", "MISSION_ITEM_REACHED"],
            blocking=True,
            timeout=_remaining_seconds(deadline, timeout_message),
        )
        if message is None:
            raise MissionTimeoutError(timeout_message)

        sequence = _message_sequence(message)
        message_type = _message_type(message)

        if sequence > 1:
            advanced_beyond_takeoff = True

        if message_type == "MISSION_CURRENT":
            if sequence not in announced_current_sequences:
                announced_current_sequences.add(sequence)
                if progress_callback is not None:
                    progress_callback(
                        "RTL" if sequence == final_sequence else f"Mission item {sequence}"
                    )
            if sequence == final_sequence:
                final_progress_seen = True
            continue

        if message_type == "MISSION_ITEM_REACHED":
            if sequence not in reached_sequences:
                reached_sequences.append(sequence)
                if progress_callback is not None:
                    progress_callback(
                        "RTL" if sequence == final_sequence else f"Mission item {sequence} reached"
                    )
            if 2 <= sequence < final_sequence:
                waypoint_reached = True
            if sequence == final_sequence:
                final_progress_seen = True
            continue

        raise MissionProgressError(
            f"Unexpected MAVLink message during AUTO mission progress: {message_type}."
        )

    if not advanced_beyond_takeoff:
        raise MissionProgressError("AUTO mission did not advance beyond takeoff.")
    if not waypoint_reached:
        raise MissionProgressError("AUTO mission did not report any waypoint reached.")

    return tuple(reached_sequences)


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


def _mode_name_from_custom_mode(connection: Any, custom_mode: int) -> Optional[str]:
    """Return a mode name from the connection mapping when available."""
    try:
        mapping = _normalized_mode_mapping(connection)
    except RuntimeError:
        return None

    for mode_name, mode_id in mapping.items():
        if mode_id == custom_mode:
            return mode_name

    return None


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


def _send_takeoff_command(connection: Any, target_altitude_m: float) -> None:
    """Send a MAVLink takeoff command without waiting for altitude confirmation."""
    if target_altitude_m <= 0:
        raise ValueError("target_altitude_m must be greater than 0.")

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


def _wait_for_takeoff_altitude(
    connection: Any,
    target_altitude_m: float,
    timeout_seconds: float,
) -> float:
    """Wait until relative altitude reaches 90% of target."""
    timeout_message = (
        f"Takeoff altitude {target_altitude_m:g} m was not reached within "
        f"{timeout_seconds:g} seconds."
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


def takeoff(
    connection: Any,
    target_altitude_m: float,
    timeout_seconds: float = DEFAULT_CONTROL_TIMEOUT_SECONDS,
) -> float:
    """Request takeoff and wait until relative altitude reaches 90% of target."""
    _send_takeoff_command(connection, target_altitude_m)
    return _wait_for_takeoff_altitude(connection, target_altitude_m, timeout_seconds)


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


def execute_auto_mission(
    connection: Any,
    mission_path: str | Path,
    takeoff_staging_altitude_m: float = 3.0,
    timeout_seconds: float = DEFAULT_CONTROL_TIMEOUT_SECONDS,
    *,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> AutoMissionResult:
    """Upload and execute a bounded AUTO mission with telemetry verification."""
    mission_item_count = upload_mission(connection, mission_path, timeout_seconds)
    if progress_callback is not None:
        progress_callback(f"Mission uploaded: {mission_item_count} items")

    set_mode(connection, "GUIDED", timeout_seconds)
    if progress_callback is not None:
        progress_callback("Mode GUIDED confirmed")

    arm_vehicle(connection, timeout_seconds)
    if progress_callback is not None:
        progress_callback("Armed confirmed")

    takeoff(connection, takeoff_staging_altitude_m, timeout_seconds)
    if progress_callback is not None:
        progress_callback("Staging altitude reached")

    set_mode(connection, "AUTO", timeout_seconds)
    if progress_callback is not None:
        progress_callback("Mode AUTO confirmed")

    reached_sequences = _wait_for_auto_mission_progress(
        connection,
        mission_item_count,
        timeout_seconds,
        progress_callback,
    )

    landed_and_disarmed = wait_until_disarmed(connection, timeout_seconds)
    if progress_callback is not None:
        progress_callback("Disarmed confirmed")

    completed = landed_and_disarmed
    return AutoMissionResult(
        mission_item_count=mission_item_count,
        reached_sequences=reached_sequences,
        final_sequence=mission_item_count - 1,
        completed=completed,
        landed_and_disarmed=landed_and_disarmed,
    )


def _wait_until_mission_sequence(
    connection: Any,
    trigger_sequence: int,
    timeout_seconds: float,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> int:
    """Wait until mission telemetry reaches or passes the requested sequence."""
    observation = wait_for_trigger(
        connection,
        MissionSequenceTrigger(trigger_sequence),
        DEFAULT_AUTO_MISSION_PATH,
        timeout_seconds,
        progress_callback=progress_callback,
    )
    if observation.mission_sequence is None:
        raise MissionTimeoutError("Mission sequence trigger did not report a sequence.")

    return observation.mission_sequence


def _observe_recovery_heartbeat(
    connection: Any,
    timeout_seconds: float,
) -> tuple[Optional[str], Optional[bool]]:
    """Observe mode and armed state after GPS recovery when HEARTBEAT is available."""
    message = connection.recv_match(
        type="HEARTBEAT",
        blocking=True,
        timeout=timeout_seconds,
    )
    if message is None:
        return None, None

    base_mode = getattr(message, "base_mode", None)
    armed = bool(int(base_mode) & MAV_MODE_FLAG_SAFETY_ARMED) if base_mode is not None else None

    custom_mode = getattr(message, "custom_mode", None)
    mode = (
        _mode_name_from_custom_mode(connection, int(custom_mode))
        if custom_mode is not None
        else None
    )

    return mode, armed


def _mission_sequence_from_trigger(trigger: Any, fallback_sequence: int) -> int:
    """Return the mission sequence carried by a mission-sequence trigger."""
    mission_sequence = getattr(trigger, "mission_sequence", None)
    return fallback_sequence if mission_sequence is None else int(mission_sequence)


def _wait_for_outage_trigger(
    connection: Any,
    trigger: Any,
    mission_path: str | Path,
    timeout_seconds: float,
    outage_trigger_sequence: int,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Any:
    """Wait for an outage trigger while preserving the legacy mission-sequence seam."""
    if isinstance(trigger, MissionSequenceTrigger):
        observed = _wait_until_mission_sequence(
            connection,
            _mission_sequence_from_trigger(trigger, outage_trigger_sequence),
            timeout_seconds,
            progress_callback=progress_callback,
        )
        if hasattr(observed, "mission_sequence"):
            return observed

        return SimpleNamespace(mission_sequence=int(observed))

    return wait_for_trigger(
        connection,
        trigger,
        mission_path,
        timeout_seconds,
        progress_callback=progress_callback,
    )


def _relative_altitude_m(message: Any) -> Optional[float]:
    """Return GLOBAL_POSITION_INT.relative_alt as meters when available."""
    relative_altitude_mm = getattr(message, "relative_alt", None)
    if relative_altitude_mm is None:
        return None

    return float(relative_altitude_mm) / 1000.0


def _recovery_evidence_from_observations(
    trigger_observation: Optional[TriggerObservation],
    minimum_altitude_m: Optional[float],
    maximum_altitude_m: Optional[float],
    observed_sequences: Sequence[int],
    landed_observed: bool,
    disarmed_observed: bool,
) -> RecoveryProgressEvidence:
    """Build immutable recovery progress evidence from local telemetry observations."""
    return RecoveryProgressEvidence(
        trigger_type=(
            trigger_observation.trigger_type
            if trigger_observation is not None
            else None
        ),
        flight_phase=(
            trigger_observation.flight_phase
            if trigger_observation is not None
            else None
        ),
        trigger_altitude_m=(
            trigger_observation.relative_altitude_m
            if trigger_observation is not None
            else None
        ),
        minimum_post_recovery_altitude_m=minimum_altitude_m,
        maximum_post_recovery_altitude_m=maximum_altitude_m,
        post_recovery_sequences=tuple(observed_sequences),
        landed_observed=landed_observed,
        disarmed_observed=disarmed_observed,
    )


def _observe_mission_progress_after_recovery(
    connection: Any,
    previous_sequence: int,
    final_sequence: int,
    timeout_seconds: float,
    trigger_observation: Optional[TriggerObservation] = None,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> RecoveryProgressEvidence:
    """Observe bounded post-recovery mission, altitude, landing, and disarm evidence."""
    deadline = _deadline(timeout_seconds)
    observed_sequences: list[int] = []
    minimum_altitude_m: Optional[float] = None
    maximum_altitude_m: Optional[float] = None
    landed_observed = False
    disarmed_observed = False

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return _recovery_evidence_from_observations(
                trigger_observation,
                minimum_altitude_m,
                maximum_altitude_m,
                observed_sequences,
                landed_observed,
                disarmed_observed,
            )

        message = connection.recv_match(
            type=[
                "MISSION_CURRENT",
                "MISSION_ITEM_REACHED",
                "GLOBAL_POSITION_INT",
                "HEARTBEAT",
            ],
            blocking=True,
            timeout=remaining,
        )
        if message is None:
            return _recovery_evidence_from_observations(
                trigger_observation,
                minimum_altitude_m,
                maximum_altitude_m,
                observed_sequences,
                landed_observed,
                disarmed_observed,
            )

        message_type = _message_type(message)

        if message_type in {"MISSION_CURRENT", "MISSION_ITEM_REACHED"} or hasattr(
            message,
            "seq",
        ):
            sequence = _message_sequence(message)
            if sequence > previous_sequence and sequence not in observed_sequences:
                observed_sequences.append(sequence)
                if progress_callback is not None:
                    progress_callback(f"Post-recovery mission sequence {sequence}")
            continue

        if message_type == "GLOBAL_POSITION_INT" or hasattr(message, "relative_alt"):
            altitude_m = _relative_altitude_m(message)
            if altitude_m is None:
                continue

            minimum_altitude_m = (
                altitude_m
                if minimum_altitude_m is None
                else min(minimum_altitude_m, altitude_m)
            )
            maximum_altitude_m = (
                altitude_m
                if maximum_altitude_m is None
                else max(maximum_altitude_m, altitude_m)
            )
            if altitude_m <= TERMINAL_LANDING_ALTITUDE_THRESHOLD_M:
                landed_observed = True
            continue

        if message_type == "HEARTBEAT" or hasattr(message, "base_mode"):
            if not _heartbeat_is_armed(message):
                disarmed_observed = True
                if landed_observed or any(
                    sequence >= final_sequence for sequence in observed_sequences
                ):
                    return _recovery_evidence_from_observations(
                        trigger_observation,
                        minimum_altitude_m,
                        maximum_altitude_m,
                        observed_sequences,
                        landed_observed,
                        disarmed_observed,
                    )
            continue


def execute_trusted_fault(
    connection: Any,
    fault_definition: Any,
    timeout_seconds: float,
    *,
    outage_duration_seconds: float = 5.0,
    injected_fix_type: float = 1.0,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Any:
    """Dispatch only explicitly trusted structured GPS fault primitives."""
    fault_type = getattr(fault_definition, "type", "gps_fix_loss")

    if fault_type == "gps_fix_loss":
        duration_seconds = getattr(
            fault_definition,
            "duration_seconds",
            outage_duration_seconds,
        )
        injected = getattr(fault_definition, "injected_fix_type", injected_fix_type)
        return inject_gps_outage(
            connection,
            float(duration_seconds),
            timeout_seconds,
            injected_fix_type=float(injected if injected is not None else injected_fix_type),
            progress_callback=progress_callback,
        )

    if fault_type == "repeated_gps_loss":
        count = getattr(fault_definition, "count", None)
        recovery_interval_seconds = getattr(
            fault_definition,
            "recovery_interval_seconds",
            None,
        )
        if count is None:
            raise ScenarioValidationError("repeated_gps_loss requires count.")
        if recovery_interval_seconds is None:
            raise ScenarioValidationError(
                "repeated_gps_loss requires recovery_interval_seconds."
            )

        return inject_repeated_gps_outage(
            connection,
            float(getattr(fault_definition, "duration_seconds")),
            int(count),
            float(recovery_interval_seconds),
            timeout_seconds,
            progress_callback=progress_callback,
        )

    if fault_type == "degraded_gps_recovery":
        degraded_fix_type = getattr(fault_definition, "degraded_fix_type", None)
        degraded_duration_seconds = getattr(
            fault_definition,
            "degraded_duration_seconds",
            None,
        )
        if degraded_fix_type is None:
            raise ScenarioValidationError("degraded_gps_recovery requires degraded_fix_type.")
        if degraded_duration_seconds is None:
            raise ScenarioValidationError(
                "degraded_gps_recovery requires degraded_duration_seconds."
            )

        return inject_degraded_gps_recovery(
            connection,
            float(getattr(fault_definition, "duration_seconds")),
            int(degraded_fix_type),
            float(degraded_duration_seconds),
            timeout_seconds,
            progress_callback=progress_callback,
        )

    raise ScenarioValidationError(f"Unsupported fault type: {fault_type}.")


def execute_auto_mission_with_gps_outage(
    connection: Any,
    mission_path: str | Path,
    outage_duration_seconds: float = 5.0,
    takeoff_staging_altitude_m: float = 3.0,
    timeout_seconds: float = DEFAULT_CONTROL_TIMEOUT_SECONDS,
    *,
    outage_trigger_sequence: int = 2,
    trigger_definition: Optional[Any] = None,
    fault_definition: Optional[Any] = None,
    injected_fix_type: float = 1.0,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> AutoMissionGpsOutageResult:
    """Run an AUTO mission and inject a controlled SITL GPS outage at a trusted trigger."""
    mission_item_count = upload_mission(connection, mission_path, timeout_seconds)
    if progress_callback is not None:
        progress_callback(f"Mission uploaded: {mission_item_count} items")

    set_mode(connection, "GUIDED", timeout_seconds)
    if progress_callback is not None:
        progress_callback("Mode GUIDED confirmed")

    arm_vehicle(connection, timeout_seconds)
    if progress_callback is not None:
        progress_callback("Armed confirmed")

    trigger = _trusted_trigger_from_definition(
        trigger_definition,
        outage_trigger_sequence,
    )
    trusted_fault_definition = fault_definition or SimpleNamespace(
        type="gps_fix_loss",
        duration_seconds=outage_duration_seconds,
        injected_fix_type=injected_fix_type,
    )
    early_takeoff_phase = (
        isinstance(trigger, FlightPhaseTrigger)
        and trigger.phase in {"takeoff", "climb"}
    )
    trigger_observation = None

    if early_takeoff_phase:
        _send_takeoff_command(connection, takeoff_staging_altitude_m)
        trigger_observation = _wait_for_outage_trigger(
            connection,
            trigger,
            mission_path,
            DEFAULT_TRIGGER_TIMEOUT_SECONDS,
            outage_trigger_sequence,
            progress_callback,
        )
        outage_result = execute_trusted_fault(
            connection,
            trusted_fault_definition,
            timeout_seconds,
            outage_duration_seconds=outage_duration_seconds,
            injected_fix_type=injected_fix_type,
            progress_callback=progress_callback,
        )
        _wait_for_takeoff_altitude(connection, takeoff_staging_altitude_m, timeout_seconds)
    else:
        takeoff(connection, takeoff_staging_altitude_m, timeout_seconds)

    if progress_callback is not None:
        progress_callback("Staging altitude reached")

    set_mode(connection, "AUTO", timeout_seconds)
    if progress_callback is not None:
        progress_callback("Mode AUTO confirmed")

    if trigger_observation is None:
        trigger_observation = _wait_for_outage_trigger(
            connection,
            trigger,
            mission_path,
            DEFAULT_TRIGGER_TIMEOUT_SECONDS,
            outage_trigger_sequence,
            progress_callback,
        )
        outage_result = execute_trusted_fault(
            connection,
            trusted_fault_definition,
            timeout_seconds,
            outage_duration_seconds=outage_duration_seconds,
            injected_fix_type=injected_fix_type,
            progress_callback=progress_callback,
        )

    trigger_sequence = (
        trigger_observation.mission_sequence
        if trigger_observation.mission_sequence is not None
        else outage_trigger_sequence
    )

    if progress_callback is not None:
        progress_callback("Observing mission after recovery")

    mode_after_recovery, remained_armed = _observe_recovery_heartbeat(
        connection,
        timeout_seconds,
    )

    final_sequence = mission_item_count - 1
    recovery_progress_evidence = _observe_mission_progress_after_recovery(
        connection,
        trigger_sequence,
        final_sequence,
        DEFAULT_MISSION_COMPLETION_TIMEOUT_SECONDS,
        trigger_observation,
        progress_callback,
    )
    mission_progress_after_recovery = (
        recovery_progress_evidence.post_recovery_sequences
    )

    eventually_disarmed = recovery_progress_evidence.disarmed_observed
    if not eventually_disarmed:
        eventually_disarmed = wait_until_disarmed(
            connection,
            timeout_seconds=DEFAULT_MISSION_COMPLETION_TIMEOUT_SECONDS,
        )
        recovery_progress_evidence = replace(
            recovery_progress_evidence,
            disarmed_observed=eventually_disarmed,
        )

    if progress_callback is not None and eventually_disarmed:
        progress_callback("Disarmed confirmed")

    final_sequence_observed = max(
        (trigger_sequence, *mission_progress_after_recovery),
        default=trigger_sequence,
    )

    return AutoMissionGpsOutageResult(
        mission_item_count=mission_item_count,
        outage_result=outage_result,
        outage_trigger_sequence=trigger_sequence,
        trigger_observation=trigger_observation,
        recovery_progress_evidence=recovery_progress_evidence,
        mode_after_recovery=mode_after_recovery,
        remained_armed_during_outage=remained_armed,
        mission_progress_after_recovery=mission_progress_after_recovery,
        final_sequence_observed=final_sequence_observed,
        eventually_disarmed=eventually_disarmed,
    )


def _trusted_trigger_from_definition(
    trigger_definition: Optional[Any],
    outage_trigger_sequence: int,
) -> Any:
    """Map trusted structured scenario trigger data to local trigger objects."""
    if trigger_definition is None:
        return MissionSequenceTrigger(outage_trigger_sequence)

    trigger_type = getattr(trigger_definition, "type", "mission_sequence")

    if trigger_type == "mission_sequence":
        mission_sequence = getattr(trigger_definition, "mission_sequence", None)
        return MissionSequenceTrigger(
            outage_trigger_sequence if mission_sequence is None else int(mission_sequence)
        )

    if trigger_type == "flight_phase":
        return FlightPhaseTrigger(str(getattr(trigger_definition, "phase")))

    if trigger_type == "between_waypoints":
        return BetweenWaypointsTrigger(
            int(getattr(trigger_definition, "from_sequence")),
            int(getattr(trigger_definition, "to_sequence")),
            float(getattr(trigger_definition, "progress_fraction")),
        )

    if trigger_type == "waypoint_transition":
        return WaypointTransitionTrigger(
            int(getattr(trigger_definition, "mission_sequence"))
        )

    raise ScenarioValidationError(f"Unsupported trigger type: {trigger_type}.")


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
        help="Actually send the bounded basic-flight state-changing MAVLink commands.",
    )
    parser.add_argument(
        "--execute-auto",
        action="store_true",
        help="Actually upload and execute the bounded AUTO mission.",
    )
    parser.add_argument(
        "--execute-gps-outage",
        action="store_true",
        help="Actually execute the bounded AUTO mission with controlled SITL GPS outage.",
    )
    parser.add_argument(
        "--execute-scenario",
        action="store_true",
        help="Actually execute a structured scenario YAML using trusted primitives.",
    )
    parser.add_argument(
        "--mission",
        default=DEFAULT_AUTO_MISSION_PATH,
        help=f"QGC WPL 110 mission path. Defaults to {DEFAULT_AUTO_MISSION_PATH}.",
    )
    parser.add_argument(
        "--scenario",
        default="scenarios/req_nav_001.yaml",
        help="Structured scenario YAML path. Defaults to scenarios/req_nav_001.yaml.",
    )
    parser.add_argument(
        "--altitude",
        type=float,
        default=3.0,
        help="Basic-flight target altitude, or AUTO staging altitude, in meters. Defaults to 3.",
    )
    parser.add_argument(
        "--gps-outage-seconds",
        type=float,
        default=5.0,
        help="Controlled SITL GPS outage duration in seconds. Defaults to 5.",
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

    execution_flags = [
        args.execute,
        args.execute_auto,
        args.execute_gps_outage,
        args.execute_scenario,
    ]
    if sum(1 for enabled in execution_flags if enabled) > 1:
        parser.error(
            "--execute, --execute-auto, --execute-gps-outage, and "
            "--execute-scenario are mutually exclusive."
        )

    if not any(execution_flags):
        print(
            "No commands sent. Re-run with --execute for basic flight, "
            "--execute-auto for AUTO mission execution, "
            "--execute-gps-outage for AUTO mission GPS outage observation, or "
            "--execute-scenario for structured scenario execution."
        )
        return 0

    if args.altitude <= 0:
        parser.error("--altitude must be greater than 0.")
    if args.gps_outage_seconds <= 0:
        parser.error("--gps-outage-seconds must be greater than 0.")

    scenario_definition = None
    if args.execute_scenario:
        try:
            scenario_definition = load_scenario(args.scenario)
        except ScenarioValidationError as exc:
            print(f"Scenario validation error: {exc}")
            return 1

        print(f"Loaded scenario: {scenario_definition.requirement_id}")
        print(f"Mission: {scenario_definition.mission.path}")
        print(f"Fault: {scenario_definition.fault.type}")
        print(f"Trigger sequence: {scenario_definition.trigger.mission_sequence}")
        print(f"Fault duration: {scenario_definition.fault.duration_seconds:g} s")

    connection = open_mavlink_connection(args.connection_string, args.timeout)
    print("Connected")

    if args.execute_scenario:
        if scenario_definition is None:
            raise RuntimeError("Scenario execution requested without loaded scenario.")

        result = execute_scenario(
            connection,
            scenario_definition,
            takeoff_staging_altitude_m=args.altitude,
            timeout_seconds=args.timeout,
            progress_callback=print,
        )
        evaluation = evaluate_req_nav_001(result, scenario_definition)
        print("Experiment completed")
        print()
        print(evaluation.summary)
        return 0 if evaluation.passed else 1

    if args.execute_gps_outage:
        result = execute_auto_mission_with_gps_outage(
            connection,
            args.mission,
            outage_duration_seconds=args.gps_outage_seconds,
            takeoff_staging_altitude_m=args.altitude,
            timeout_seconds=args.timeout,
            progress_callback=print,
        )
        evaluation = evaluate_req_nav_001(result)
        print("Experiment completed")
        print()
        print(evaluation.summary)
        return 0 if evaluation.passed else 1

    if args.execute_auto:
        result = execute_auto_mission(
            connection,
            args.mission,
            takeoff_staging_altitude_m=args.altitude,
            timeout_seconds=args.timeout,
            progress_callback=print,
        )
        if result.completed and result.landed_and_disarmed:
            print("AUTO mission completed successfully")
        return 0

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
