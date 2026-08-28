"""Deterministic trusted trigger evaluation for mission fault injection."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

try:
    from src.telemetry import MAV_MODE_FLAG_SAFETY_ARMED, VehicleState
except ModuleNotFoundError:
    from telemetry import MAV_MODE_FLAG_SAFETY_ARMED, VehicleState  # type: ignore[no-redef]


DEFAULT_TRIGGER_TIMEOUT_SECONDS = 60.0

TRIGGER_MISSION_SEQUENCE = "mission_sequence"
TRIGGER_FLIGHT_PHASE = "flight_phase"
TRIGGER_BETWEEN_WAYPOINTS = "between_waypoints"
TRIGGER_WAYPOINT_TRANSITION = "waypoint_transition"

SUPPORTED_TRIGGER_TYPES = frozenset(
    {
        TRIGGER_MISSION_SEQUENCE,
        TRIGGER_FLIGHT_PHASE,
        TRIGGER_BETWEEN_WAYPOINTS,
        TRIGGER_WAYPOINT_TRANSITION,
    }
)

PHASE_TAKEOFF = "takeoff"
PHASE_CLIMB = "climb"
PHASE_CRUISE = "cruise"
PHASE_DESCENT = "descent"
PHASE_LANDING = "landing"
PHASE_RTL = "rtl"

SUPPORTED_FLIGHT_PHASES = frozenset(
    {
        PHASE_TAKEOFF,
        PHASE_CLIMB,
        PHASE_CRUISE,
        PHASE_DESCENT,
        PHASE_LANDING,
        PHASE_RTL,
    }
)

AIRBORNE_ALTITUDE_THRESHOLD_M = 0.5
TAKEOFF_PHASE_MAX_ALTITUDE_M = 2.0
LANDING_ALTITUDE_THRESHOLD_M = 1.5
CLIMB_RATE_THRESHOLD_MPS = 0.3
DESCENT_RATE_THRESHOLD_MPS = -0.3
STABLE_VERTICAL_SPEED_THRESHOLD_MPS = 0.2
EARTH_RADIUS_M = 6371000.0


class TriggerTimeoutError(TimeoutError):
    """Raised when a trusted trigger condition is not observed before timeout."""


class TriggerConfigurationError(ValueError):
    """Raised when a trusted trigger definition is incomplete or invalid."""


@dataclass(frozen=True)
class MissionSequenceTrigger:
    """Trigger when mission telemetry reaches or passes a sequence."""

    mission_sequence: int
    type: str = TRIGGER_MISSION_SEQUENCE


@dataclass(frozen=True)
class FlightPhaseTrigger:
    """Trigger when deterministic local telemetry matches a flight phase."""

    phase: str
    type: str = TRIGGER_FLIGHT_PHASE


@dataclass(frozen=True)
class BetweenWaypointsTrigger:
    """Trigger when geometric progress along a mission leg reaches a fraction."""

    from_sequence: int
    to_sequence: int
    progress_fraction: float
    type: str = TRIGGER_BETWEEN_WAYPOINTS


@dataclass(frozen=True)
class WaypointTransitionTrigger:
    """Trigger when mission telemetry advances into a requested sequence."""

    mission_sequence: int
    type: str = TRIGGER_WAYPOINT_TRANSITION


TrustedTrigger = (
    MissionSequenceTrigger
    | FlightPhaseTrigger
    | BetweenWaypointsTrigger
    | WaypointTransitionTrigger
)


@dataclass(frozen=True)
class MissionWaypoint:
    """Trusted mission waypoint coordinates from a QGC WPL mission item."""

    sequence: int
    latitude_deg: float
    longitude_deg: float


@dataclass(frozen=True)
class TriggerObservation:
    """Immutable evidence that a trusted trigger condition was observed."""

    trigger_type: str
    observed_monotonic_time: float
    mission_sequence: Optional[int] = None
    relative_altitude_m: Optional[float] = None
    mode: Optional[str] = None
    progress_fraction: Optional[float] = None
    flight_phase: Optional[str] = None


def climb_rate_mps_from_global_position_int_vz(vz_cm_s: Any) -> float:
    """Convert MAVLink GLOBAL_POSITION_INT.vz to climb rate, positive upward."""
    return -float(vz_cm_s) / 100.0


def _required_non_negative_sequence(value: int, field_name: str) -> int:
    if value < 0:
        raise TriggerConfigurationError(f"{field_name} must be non-negative.")

    return value


def _validate_trigger(trigger: TrustedTrigger) -> None:
    if isinstance(trigger, MissionSequenceTrigger):
        _required_non_negative_sequence(trigger.mission_sequence, "mission_sequence")
        return

    if isinstance(trigger, FlightPhaseTrigger):
        if trigger.phase not in SUPPORTED_FLIGHT_PHASES:
            raise TriggerConfigurationError(f"Unsupported flight phase: {trigger.phase}.")
        return

    if isinstance(trigger, BetweenWaypointsTrigger):
        _required_non_negative_sequence(trigger.from_sequence, "from_sequence")
        _required_non_negative_sequence(trigger.to_sequence, "to_sequence")
        if not 0.0 <= trigger.progress_fraction <= 1.0:
            raise TriggerConfigurationError("progress_fraction must be between 0 and 1.")
        return

    if isinstance(trigger, WaypointTransitionTrigger):
        _required_non_negative_sequence(trigger.mission_sequence, "mission_sequence")
        return

    raise TriggerConfigurationError(f"Unsupported trigger definition: {trigger!r}.")


def flight_phase_matches(state: VehicleState, phase: str) -> bool:
    """Return whether local telemetry satisfies an explicit flight-phase predicate."""
    if phase not in SUPPORTED_FLIGHT_PHASES:
        raise TriggerConfigurationError(f"Unsupported flight phase: {phase}.")

    mode = state.mode.upper()
    climb_rate_mps = state.climb_rate_mps

    if phase == PHASE_RTL:
        return mode == "RTL"

    if phase == PHASE_LANDING:
        if mode == "LAND":
            return True
        return (
            state.armed
            and state.relative_altitude_m <= LANDING_ALTITUDE_THRESHOLD_M
            and climb_rate_mps is not None
            and climb_rate_mps <= DESCENT_RATE_THRESHOLD_MPS
        )

    if not state.armed or climb_rate_mps is None:
        return False

    if phase == PHASE_TAKEOFF:
        return (
            state.relative_altitude_m >= AIRBORNE_ALTITUDE_THRESHOLD_M
            and state.relative_altitude_m <= TAKEOFF_PHASE_MAX_ALTITUDE_M
            and climb_rate_mps >= CLIMB_RATE_THRESHOLD_MPS
            and mode != "AUTO"
        )

    if phase == PHASE_CLIMB:
        return (
            state.relative_altitude_m > AIRBORNE_ALTITUDE_THRESHOLD_M
            and climb_rate_mps >= CLIMB_RATE_THRESHOLD_MPS
        )

    if phase == PHASE_DESCENT:
        return (
            state.relative_altitude_m > LANDING_ALTITUDE_THRESHOLD_M
            and climb_rate_mps <= DESCENT_RATE_THRESHOLD_MPS
            and mode not in {"LAND", "RTL"}
        )

    if phase == PHASE_CRUISE:
        return (
            mode == "AUTO"
            and abs(climb_rate_mps) <= STABLE_VERTICAL_SPEED_THRESHOLD_MPS
        )

    return False


def observed_flight_phase(state: VehicleState) -> Optional[str]:
    """Return the first matching deterministic phase for a telemetry snapshot."""
    for phase in (
        PHASE_RTL,
        PHASE_LANDING,
        PHASE_TAKEOFF,
        PHASE_CLIMB,
        PHASE_DESCENT,
        PHASE_CRUISE,
    ):
        if flight_phase_matches(state, phase):
            return phase

    return None


def _message_sequence(message: Any) -> int:
    sequence = getattr(message, "seq", None)
    if sequence is None:
        raise RuntimeError("MAVLink mission message missing seq.")

    return int(sequence)


def _message_type(message: Any) -> Optional[str]:
    get_type = getattr(message, "get_type", None)
    if callable(get_type):
        return str(get_type())

    message_type = getattr(message, "message_type", None)
    return str(message_type) if message_type is not None else None


def _mode_from_mapping(connection: Any, custom_mode: int) -> Optional[str]:
    mode_mapping_method = getattr(connection, "mode_mapping", None)
    if not callable(mode_mapping_method):
        return None

    mapping = mode_mapping_method()
    if not mapping:
        return None

    for mode_name, mode_id in mapping.items():
        if int(mode_id) == custom_mode:
            return str(mode_name).upper()

    return None


def _vehicle_state_from_messages(
    connection: Any,
    heartbeat: Any,
    global_position: Any,
    mission_sequence: Optional[int],
) -> VehicleState:
    base_mode = int(getattr(heartbeat, "base_mode", 0))
    custom_mode = int(getattr(heartbeat, "custom_mode", 0))
    relative_altitude_m = float(getattr(global_position, "relative_alt")) / 1000.0
    vz = getattr(global_position, "vz", None)

    return VehicleState(
        armed=bool(base_mode & MAV_MODE_FLAG_SAFETY_ARMED),
        mode=_mode_from_mapping(connection, custom_mode) or str(custom_mode),
        relative_altitude_m=relative_altitude_m,
        gps_fix_type=0,
        satellites_visible=0,
        climb_rate_mps=(
            climb_rate_mps_from_global_position_int_vz(vz)
            if vz is not None
            else None
        ),
        latitude_deg=(
            float(getattr(global_position, "lat")) / 10000000.0
            if getattr(global_position, "lat", None) is not None
            else None
        ),
        longitude_deg=(
            float(getattr(global_position, "lon")) / 10000000.0
            if getattr(global_position, "lon", None) is not None
            else None
        ),
        current_mission_sequence=mission_sequence,
    )


def _trigger_timeout(trigger: TrustedTrigger, timeout_seconds: float, last_state: str) -> TriggerTimeoutError:
    return TriggerTimeoutError(
        f"Timed out after {timeout_seconds:g} seconds waiting for "
        f"{trigger.type} trigger {trigger}. Last observed state: {last_state}."
    )


def _wait_for_mission_sequence(
    connection: Any,
    trigger: MissionSequenceTrigger,
    timeout_seconds: float,
    progress_callback: Optional[Any],
) -> TriggerObservation:
    timeout_at = time.monotonic() + timeout_seconds
    last_state = "none"

    while True:
        remaining = timeout_at - time.monotonic()
        if remaining <= 0:
            raise _trigger_timeout(trigger, timeout_seconds, last_state)

        message = connection.recv_match(
            type=["MISSION_CURRENT", "MISSION_ITEM_REACHED"],
            blocking=True,
            timeout=remaining,
        )
        if message is None:
            raise _trigger_timeout(trigger, timeout_seconds, last_state)

        sequence = _message_sequence(message)
        last_state = f"mission_sequence={sequence}"
        if sequence >= trigger.mission_sequence:
            if progress_callback is not None:
                progress_callback(f"Trigger mission sequence {sequence}")
            return TriggerObservation(
                trigger_type=trigger.type,
                observed_monotonic_time=time.monotonic(),
                mission_sequence=sequence,
            )


def _wait_for_waypoint_transition(
    connection: Any,
    trigger: WaypointTransitionTrigger,
    timeout_seconds: float,
    progress_callback: Optional[Any],
) -> TriggerObservation:
    timeout_at = time.monotonic() + timeout_seconds
    previous_sequence: Optional[int] = None
    last_state = "none"

    while True:
        remaining = timeout_at - time.monotonic()
        if remaining <= 0:
            raise _trigger_timeout(trigger, timeout_seconds, last_state)

        message = connection.recv_match(
            type=["MISSION_CURRENT", "MISSION_ITEM_REACHED"],
            blocking=True,
            timeout=remaining,
        )
        if message is None:
            raise _trigger_timeout(trigger, timeout_seconds, last_state)

        sequence = _message_sequence(message)
        last_state = f"previous_sequence={previous_sequence}, mission_sequence={sequence}"
        if (
            previous_sequence is not None
            and previous_sequence < trigger.mission_sequence <= sequence
        ):
            if progress_callback is not None:
                progress_callback(f"Trigger waypoint transition into sequence {sequence}")
            return TriggerObservation(
                trigger_type=trigger.type,
                observed_monotonic_time=time.monotonic(),
                mission_sequence=sequence,
            )

        previous_sequence = sequence


def _mission_waypoints(mission_path: str | Path) -> dict[int, MissionWaypoint]:
    path = Path(mission_path)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise TriggerConfigurationError(f"Could not read mission file {path}: {exc}") from exc

    waypoints: dict[int, MissionWaypoint] = {}
    for line in lines[1:]:
        fields = line.split()
        if len(fields) != 12:
            continue

        try:
            sequence = int(fields[0])
            latitude_deg = float(fields[8])
            longitude_deg = float(fields[9])
        except ValueError:
            continue

        waypoints[sequence] = MissionWaypoint(
            sequence=sequence,
            latitude_deg=latitude_deg,
            longitude_deg=longitude_deg,
        )

    return waypoints


def _leg_waypoints(
    mission_path: str | Path,
    from_sequence: int,
    to_sequence: int,
) -> tuple[MissionWaypoint, MissionWaypoint]:
    waypoints = _mission_waypoints(mission_path)
    try:
        start = waypoints[from_sequence]
        end = waypoints[to_sequence]
    except KeyError as exc:
        raise TriggerConfigurationError(
            f"Mission does not contain waypoint sequence {exc.args[0]}."
        ) from exc

    if start.latitude_deg == end.latitude_deg and start.longitude_deg == end.longitude_deg:
        raise TriggerConfigurationError(
            f"Mission leg {from_sequence}->{to_sequence} has zero length."
        )

    return start, end


def _flat_xy_m(
    latitude_deg: float,
    longitude_deg: float,
    origin_latitude_deg: float,
    origin_longitude_deg: float,
) -> tuple[float, float]:
    """Approximate local tangent-plane coordinates for short SITL mission legs."""
    lat = math.radians(latitude_deg)
    lon = math.radians(longitude_deg)
    origin_lat = math.radians(origin_latitude_deg)
    origin_lon = math.radians(origin_longitude_deg)
    mean_lat = (lat + origin_lat) / 2.0

    return (
        (lon - origin_lon) * math.cos(mean_lat) * EARTH_RADIUS_M,
        (lat - origin_lat) * EARTH_RADIUS_M,
    )


def leg_progress_fraction(
    start: MissionWaypoint,
    end: MissionWaypoint,
    latitude_deg: float,
    longitude_deg: float,
) -> float:
    """Project a position onto a mission leg and return clamped along-track progress."""
    end_x, end_y = _flat_xy_m(
        end.latitude_deg,
        end.longitude_deg,
        start.latitude_deg,
        start.longitude_deg,
    )
    pos_x, pos_y = _flat_xy_m(
        latitude_deg,
        longitude_deg,
        start.latitude_deg,
        start.longitude_deg,
    )

    length_squared = end_x * end_x + end_y * end_y
    if length_squared <= 0:
        raise TriggerConfigurationError(
            f"Mission leg {start.sequence}->{end.sequence} has zero length."
        )

    progress = (pos_x * end_x + pos_y * end_y) / length_squared
    return min(1.0, max(0.0, progress))


def _wait_for_between_waypoints(
    connection: Any,
    trigger: BetweenWaypointsTrigger,
    mission_path: str | Path,
    timeout_seconds: float,
    progress_callback: Optional[Any],
) -> TriggerObservation:
    start, end = _leg_waypoints(
        mission_path,
        trigger.from_sequence,
        trigger.to_sequence,
    )
    timeout_at = time.monotonic() + timeout_seconds
    current_sequence: Optional[int] = None
    last_state = "mission_sequence=unknown, progress_fraction=unknown"

    while True:
        remaining = timeout_at - time.monotonic()
        if remaining <= 0:
            raise _trigger_timeout(trigger, timeout_seconds, last_state)

        message = connection.recv_match(
            type=["MISSION_CURRENT", "GLOBAL_POSITION_INT"],
            blocking=True,
            timeout=remaining,
        )
        if message is None:
            raise _trigger_timeout(trigger, timeout_seconds, last_state)

        message_type = _message_type(message)
        if message_type == "MISSION_CURRENT" or (
            message_type is None and hasattr(message, "seq")
        ):
            current_sequence = _message_sequence(message)
            last_state = (
                f"mission_sequence={current_sequence}, progress_fraction=unknown"
            )
            if current_sequence > trigger.to_sequence:
                raise TriggerTimeoutError(
                    f"Mission sequence advanced beyond target leg "
                    f"{trigger.from_sequence}->{trigger.to_sequence} before observing "
                    f"progress_fraction >= {trigger.progress_fraction:g}. "
                    f"Last observed state: {last_state}."
                )
            continue

        if message_type != "GLOBAL_POSITION_INT" and not (
            hasattr(message, "lat") and hasattr(message, "lon")
        ):
            raise RuntimeError(
                f"Unexpected MAVLink message during between_waypoints trigger: "
                f"{message_type}."
            )

        if current_sequence is None or current_sequence < trigger.from_sequence:
            last_state = (
                f"mission_sequence={current_sequence}, "
                f"waiting_for_from_sequence={trigger.from_sequence}"
            )
            continue

        if current_sequence > trigger.to_sequence:
            raise TriggerTimeoutError(
                f"Mission sequence advanced beyond target leg "
                f"{trigger.from_sequence}->{trigger.to_sequence} before observing "
                f"progress_fraction >= {trigger.progress_fraction:g}. "
                f"Last observed state: {last_state}."
            )

        lat = getattr(message, "lat", None)
        lon = getattr(message, "lon", None)
        if lat is None or lon is None:
            raise RuntimeError("GLOBAL_POSITION_INT message missing lat/lon.")

        latitude_deg = float(lat) / 10000000.0
        longitude_deg = float(lon) / 10000000.0
        progress = leg_progress_fraction(start, end, latitude_deg, longitude_deg)
        last_state = (
            f"mission_sequence={current_sequence}, progress_fraction={progress:.3f}"
        )

        if progress >= trigger.progress_fraction:
            if progress_callback is not None:
                progress_callback(f"Trigger leg progress {progress:.3f}")
            return TriggerObservation(
                trigger_type=trigger.type,
                observed_monotonic_time=time.monotonic(),
                mission_sequence=trigger.from_sequence,
                progress_fraction=progress,
            )


def _wait_for_flight_phase(
    connection: Any,
    trigger: FlightPhaseTrigger,
    timeout_seconds: float,
    progress_callback: Optional[Any],
) -> TriggerObservation:
    timeout_at = time.monotonic() + timeout_seconds
    heartbeat = None
    global_position = None
    mission_sequence: Optional[int] = None
    last_state = "none"

    while True:
        remaining = timeout_at - time.monotonic()
        if remaining <= 0:
            raise _trigger_timeout(trigger, timeout_seconds, last_state)

        message = connection.recv_match(
            type=["HEARTBEAT", "GLOBAL_POSITION_INT", "MISSION_CURRENT"],
            blocking=True,
            timeout=remaining,
        )
        if message is None:
            raise _trigger_timeout(trigger, timeout_seconds, last_state)

        message_type = getattr(message, "message_type", None)
        get_type = getattr(message, "get_type", None)
        if callable(get_type):
            message_type = get_type()

        if message_type == "HEARTBEAT" or hasattr(message, "base_mode"):
            heartbeat = message
        elif message_type == "MISSION_CURRENT" or hasattr(message, "seq"):
            mission_sequence = _message_sequence(message)
        else:
            global_position = message

        if heartbeat is None or global_position is None:
            continue

        state = _vehicle_state_from_messages(
            connection,
            heartbeat,
            global_position,
            mission_sequence,
        )
        last_state = (
            f"mode={state.mode}, armed={state.armed}, "
            f"relative_altitude_m={state.relative_altitude_m:g}, "
            f"climb_rate_mps={state.climb_rate_mps}"
        )
        if flight_phase_matches(state, trigger.phase):
            if progress_callback is not None:
                progress_callback(f"Trigger flight phase {trigger.phase}")
            return TriggerObservation(
                trigger_type=trigger.type,
                observed_monotonic_time=time.monotonic(),
                mission_sequence=mission_sequence,
                relative_altitude_m=state.relative_altitude_m,
                mode=state.mode,
                flight_phase=trigger.phase,
            )


def wait_for_trigger(
    connection: Any,
    trigger: TrustedTrigger,
    mission_path: str | Path,
    timeout_seconds: float = DEFAULT_TRIGGER_TIMEOUT_SECONDS,
    *,
    progress_callback: Optional[Any] = None,
) -> TriggerObservation:
    """Wait for one trusted trigger condition using bounded deterministic telemetry."""
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be greater than 0.")

    _validate_trigger(trigger)

    if isinstance(trigger, MissionSequenceTrigger):
        return _wait_for_mission_sequence(
            connection,
            trigger,
            timeout_seconds,
            progress_callback,
        )

    if isinstance(trigger, FlightPhaseTrigger):
        return _wait_for_flight_phase(
            connection,
            trigger,
            timeout_seconds,
            progress_callback,
        )

    if isinstance(trigger, BetweenWaypointsTrigger):
        return _wait_for_between_waypoints(
            connection,
            trigger,
            mission_path,
            timeout_seconds,
            progress_callback,
        )

    if isinstance(trigger, WaypointTransitionTrigger):
        return _wait_for_waypoint_transition(
            connection,
            trigger,
            timeout_seconds,
            progress_callback,
        )

    raise TriggerConfigurationError(f"Unsupported trigger definition: {trigger!r}.")
