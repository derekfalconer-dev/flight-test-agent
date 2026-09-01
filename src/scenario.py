"""Strict scenario configuration loading and trusted scenario execution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - exercised only without PyYAML.
    yaml = None  # type: ignore[assignment]


SUPPORTED_FAULT_TYPES = frozenset(
    {"gps_fix_loss", "repeated_gps_loss", "degraded_gps_recovery"}
)
TRUSTED_DEGRADED_GPS_FIX_TYPES = frozenset({2})
SUPPORTED_TRIGGER_TYPES = frozenset(
    {"mission_sequence", "flight_phase", "between_waypoints", "waypoint_transition"}
)
SUPPORTED_FLIGHT_PHASES = frozenset({"takeoff", "climb", "cruise", "descent", "landing", "rtl"})


class ScenarioValidationError(ValueError):
    """Raised when a scenario YAML file is missing or unsafe/invalid."""


@dataclass(frozen=True)
class MissionDefinition:
    """Mission file configuration for a scenario."""

    path: str


@dataclass(frozen=True)
class TriggerDefinition:
    """Scenario trigger configuration."""

    type: str
    mission_sequence: Optional[int] = None
    phase: Optional[str] = None
    from_sequence: Optional[int] = None
    to_sequence: Optional[int] = None
    progress_fraction: Optional[float] = None


@dataclass(frozen=True)
class FaultDefinition:
    """Supported fault injection configuration."""

    type: str
    duration_seconds: float
    injected_fix_type: Optional[int] = None
    count: Optional[int] = None
    recovery_interval_seconds: Optional[float] = None
    degraded_fix_type: Optional[int] = None
    degraded_duration_seconds: Optional[float] = None


@dataclass(frozen=True)
class AcceptanceDefinition:
    """Scenario-specific deterministic acceptance thresholds."""

    gps_loss_fix_type_below: int
    gps_recovery_fix_type_at_least: int
    gps_recovery_satellites_greater_than: int
    require_remained_armed: bool
    require_mission_progress_after_recovery: bool
    require_eventual_disarm: bool


@dataclass(frozen=True)
class ScenarioDefinition:
    """Small immutable definition of one supported flight-test scenario."""

    requirement_id: str
    requirement_text: str
    mission: MissionDefinition
    trigger: TriggerDefinition
    fault: FaultDefinition
    acceptance: AcceptanceDefinition


def _load_yaml_mapping(path: Path) -> Mapping[str, Any]:
    """Load a YAML document as plain data and require a top-level mapping."""
    if yaml is None:
        raise ScenarioValidationError("PyYAML is required to load scenario files.")

    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ScenarioValidationError(f"Could not read scenario file {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ScenarioValidationError(f"Invalid YAML in scenario file {path}: {exc}") from exc

    if not isinstance(loaded, dict):
        raise ScenarioValidationError("Scenario file must contain a YAML mapping.")

    return loaded


def _reject_unknown_fields(
    source: Mapping[str, Any],
    allowed_fields: frozenset[str],
    section_name: str,
) -> None:
    """Reject fields outside the trusted scenario schema."""
    unknown_fields = sorted(set(source) - allowed_fields)
    if unknown_fields:
        joined_fields = ", ".join(unknown_fields)
        raise ScenarioValidationError(
            f"Unsupported field(s) in {section_name}: {joined_fields}."
        )


def _required_mapping(source: Mapping[str, Any], field_name: str) -> Mapping[str, Any]:
    """Return a required child mapping."""
    if field_name not in source:
        raise ScenarioValidationError(f"Missing {field_name} section.")

    value = source[field_name]

    # YAML parses an empty section such as "mission:" as None.
    # Treat that as an empty mapping so field-level validation can
    # report the precise missing field, e.g. mission.path.
    if value is None:
        return {}

    if not isinstance(value, dict):
        raise ScenarioValidationError(f"Invalid {field_name} section.")

    return value


def _required_field(source: Mapping[str, Any], field_name: str, section_name: str) -> Any:
    """Return a required field from a section."""
    if field_name not in source:
        raise ScenarioValidationError(
            f"Missing required field {section_name}.{field_name}."
        )

    return source[field_name]


def _required_string(source: Mapping[str, Any], field_name: str, section_name: str) -> str:
    """Return a required non-empty string field."""
    value = _required_field(source, field_name, section_name)
    if not isinstance(value, str) or not value.strip():
        raise ScenarioValidationError(
            f"{section_name}.{field_name} must be a non-empty string."
        )

    return value.strip()


def _required_int(source: Mapping[str, Any], field_name: str, section_name: str) -> int:
    """Return a required integer field, rejecting booleans."""
    value = _required_field(source, field_name, section_name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ScenarioValidationError(f"{section_name}.{field_name} must be an integer.")

    return value


def _required_float(source: Mapping[str, Any], field_name: str, section_name: str) -> float:
    """Return a required numeric field, rejecting booleans."""
    value = _required_field(source, field_name, section_name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScenarioValidationError(f"{section_name}.{field_name} must be numeric.")

    return float(value)


def _required_bool(source: Mapping[str, Any], field_name: str, section_name: str) -> bool:
    """Return a required boolean field."""
    value = _required_field(source, field_name, section_name)
    if not isinstance(value, bool):
        raise ScenarioValidationError(f"{section_name}.{field_name} must be boolean.")

    return value


def validate_scenario_data(data: Mapping[str, Any]) -> ScenarioDefinition:
    """Validate trusted scenario-shaped data from YAML or generated proposals."""
    if not isinstance(data, Mapping):
        raise ScenarioValidationError("Scenario data must be a mapping.")

    _reject_unknown_fields(
        data,
        frozenset({"requirement", "mission", "trigger", "fault", "acceptance"}),
        "scenario",
    )

    requirement = _required_mapping(data, "requirement")
    mission = _required_mapping(data, "mission")
    trigger = _required_mapping(data, "trigger")
    fault = _required_mapping(data, "fault")
    acceptance = _required_mapping(data, "acceptance")

    _reject_unknown_fields(requirement, frozenset({"id", "text"}), "requirement")
    _reject_unknown_fields(mission, frozenset({"path"}), "mission")
    _reject_unknown_fields(
        acceptance,
        frozenset(
            {
                "gps_loss_fix_type_below",
                "gps_recovery_fix_type_at_least",
                "gps_recovery_satellites_greater_than",
                "require_remained_armed",
                "require_mission_progress_after_recovery",
                "require_eventual_disarm",
            }
        ),
        "acceptance",
    )

    requirement_id = _required_string(requirement, "id", "requirement")
    requirement_text = _required_string(requirement, "text", "requirement")
    mission_path = _required_string(mission, "path", "mission")

    fault_type = _required_string(fault, "type", "fault")
    if fault_type not in SUPPORTED_FAULT_TYPES:
        raise ScenarioValidationError(f"Unsupported fault type: {fault_type}.")

    allowed_fault_fields_by_type = {
        "gps_fix_loss": frozenset({"type", "duration_seconds", "injected_fix_type"}),
        "repeated_gps_loss": frozenset(
            {"type", "duration_seconds", "count", "recovery_interval_seconds"}
        ),
        "degraded_gps_recovery": frozenset(
            {
                "type",
                "duration_seconds",
                "degraded_fix_type",
                "degraded_duration_seconds",
            }
        ),
    }
    _reject_unknown_fields(fault, allowed_fault_fields_by_type[fault_type], "fault")

    trigger_type = trigger.get("type", "mission_sequence")
    if not isinstance(trigger_type, str) or not trigger_type.strip():
        raise ScenarioValidationError("trigger.type must be a non-empty string.")
    trigger_type = trigger_type.strip()
    if trigger_type not in SUPPORTED_TRIGGER_TYPES:
        raise ScenarioValidationError(f"Unsupported trigger type: {trigger_type}.")

    allowed_trigger_fields_by_type = {
        "mission_sequence": frozenset({"type", "mission_sequence"}),
        "flight_phase": frozenset({"type", "phase"}),
        "between_waypoints": frozenset(
            {"type", "from_sequence", "to_sequence", "progress_fraction"}
        ),
        "waypoint_transition": frozenset({"type", "mission_sequence"}),
    }
    _reject_unknown_fields(
        trigger,
        allowed_trigger_fields_by_type[trigger_type],
        "trigger",
    )

    mission_sequence: Optional[int] = None
    phase: Optional[str] = None
    from_sequence: Optional[int] = None
    to_sequence: Optional[int] = None
    progress_fraction: Optional[float] = None

    if trigger_type in {"mission_sequence", "waypoint_transition"}:
        mission_sequence = _required_int(trigger, "mission_sequence", "trigger")
        if mission_sequence < 0:
            raise ScenarioValidationError("trigger.mission_sequence must be non-negative.")

    if trigger_type == "flight_phase":
        phase = _required_string(trigger, "phase", "trigger")
        if phase not in SUPPORTED_FLIGHT_PHASES:
            raise ScenarioValidationError(f"Unsupported flight phase: {phase}.")

    if trigger_type == "between_waypoints":
        from_sequence = _required_int(trigger, "from_sequence", "trigger")
        to_sequence = _required_int(trigger, "to_sequence", "trigger")
        progress_fraction = _required_float(trigger, "progress_fraction", "trigger")
        if from_sequence < 0:
            raise ScenarioValidationError("trigger.from_sequence must be non-negative.")
        if to_sequence < 0:
            raise ScenarioValidationError("trigger.to_sequence must be non-negative.")
        if not 0.0 <= progress_fraction <= 1.0:
            raise ScenarioValidationError(
                "trigger.progress_fraction must be between 0 and 1."
            )

    duration_seconds = _required_float(fault, "duration_seconds", "fault")
    if duration_seconds <= 0:
        raise ScenarioValidationError("fault.duration_seconds must be greater than 0.")

    injected_fix_type: Optional[int] = None
    count: Optional[int] = None
    recovery_interval_seconds: Optional[float] = None
    degraded_fix_type: Optional[int] = None
    degraded_duration_seconds: Optional[float] = None

    if fault_type == "gps_fix_loss":
        injected_fix_type = _required_int(fault, "injected_fix_type", "fault")
        if injected_fix_type < 0:
            raise ScenarioValidationError("fault.injected_fix_type must be non-negative.")

    if fault_type == "repeated_gps_loss":
        count = _required_int(fault, "count", "fault")
        if count <= 0:
            raise ScenarioValidationError("fault.count must be greater than 0.")

        recovery_interval_seconds = _required_float(
            fault,
            "recovery_interval_seconds",
            "fault",
        )
        if recovery_interval_seconds < 0:
            raise ScenarioValidationError(
                "fault.recovery_interval_seconds must be non-negative."
            )

    if fault_type == "degraded_gps_recovery":
        degraded_fix_type = _required_int(fault, "degraded_fix_type", "fault")
        if degraded_fix_type not in TRUSTED_DEGRADED_GPS_FIX_TYPES:
            raise ScenarioValidationError(
                "fault.degraded_fix_type must be a trusted degraded GPS fix type."
            )

        degraded_duration_seconds = _required_float(
            fault,
            "degraded_duration_seconds",
            "fault",
        )
        if degraded_duration_seconds <= 0:
            raise ScenarioValidationError(
                "fault.degraded_duration_seconds must be greater than 0."
            )

    gps_loss_fix_type_below = _required_int(
        acceptance,
        "gps_loss_fix_type_below",
        "acceptance",
    )
    if gps_loss_fix_type_below <= 0:
        raise ScenarioValidationError(
            "acceptance.gps_loss_fix_type_below must be greater than 0."
        )

    gps_recovery_fix_type_at_least = _required_int(
        acceptance,
        "gps_recovery_fix_type_at_least",
        "acceptance",
    )
    if gps_recovery_fix_type_at_least < 0:
        raise ScenarioValidationError(
            "acceptance.gps_recovery_fix_type_at_least must be non-negative."
        )

    gps_recovery_satellites_greater_than = _required_int(
        acceptance,
        "gps_recovery_satellites_greater_than",
        "acceptance",
    )
    if gps_recovery_satellites_greater_than < 0:
        raise ScenarioValidationError(
            "acceptance.gps_recovery_satellites_greater_than must be non-negative."
        )

    return ScenarioDefinition(
        requirement_id=requirement_id,
        requirement_text=requirement_text,
        mission=MissionDefinition(path=mission_path),
        trigger=TriggerDefinition(
            type=trigger_type,
            mission_sequence=mission_sequence,
            phase=phase,
            from_sequence=from_sequence,
            to_sequence=to_sequence,
            progress_fraction=progress_fraction,
        ),
        fault=FaultDefinition(
            type=fault_type,
            duration_seconds=duration_seconds,
            injected_fix_type=injected_fix_type,
            count=count,
            recovery_interval_seconds=recovery_interval_seconds,
            degraded_fix_type=degraded_fix_type,
            degraded_duration_seconds=degraded_duration_seconds,
        ),
        acceptance=AcceptanceDefinition(
            gps_loss_fix_type_below=gps_loss_fix_type_below,
            gps_recovery_fix_type_at_least=gps_recovery_fix_type_at_least,
            gps_recovery_satellites_greater_than=(
                gps_recovery_satellites_greater_than
            ),
            require_remained_armed=_required_bool(
                acceptance,
                "require_remained_armed",
                "acceptance",
            ),
            require_mission_progress_after_recovery=_required_bool(
                acceptance,
                "require_mission_progress_after_recovery",
                "acceptance",
            ),
            require_eventual_disarm=_required_bool(
                acceptance,
                "require_eventual_disarm",
                "acceptance",
            ),
        ),
    )


def load_scenario(path: str | Path) -> ScenarioDefinition:
    """Load and validate one trusted structured scenario YAML file."""
    return validate_scenario_data(_load_yaml_mapping(Path(path)))


def execute_scenario(
    connection: Any,
    scenario: ScenarioDefinition,
    takeoff_staging_altitude_m: float = 3.0,
    timeout_seconds: float = 30.0,
    *,
    progress_callback: Optional[Any] = None,
) -> Any:
    """Execute a validated scenario using only explicitly trusted primitives."""
    try:
        from src import mission_runner
    except ModuleNotFoundError:
        import mission_runner  # type: ignore[no-redef]

    return mission_runner.execute_auto_mission_with_gps_outage(
        connection,
        scenario.mission.path,
        outage_duration_seconds=scenario.fault.duration_seconds,
        takeoff_staging_altitude_m=takeoff_staging_altitude_m,
        timeout_seconds=timeout_seconds,
        outage_trigger_sequence=scenario.trigger.mission_sequence or 0,
        trigger_definition=scenario.trigger,
        fault_definition=scenario.fault,
        injected_fix_type=(
            scenario.fault.injected_fix_type
            if scenario.fault.injected_fix_type is not None
            else 1
        ),
        progress_callback=progress_callback,
    )
