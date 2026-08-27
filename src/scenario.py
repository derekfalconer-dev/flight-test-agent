"""Strict scenario configuration loading and trusted scenario execution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - exercised only without PyYAML.
    yaml = None  # type: ignore[assignment]


SUPPORTED_FAULT_TYPES = frozenset({"gps_fix_loss"})


class ScenarioValidationError(ValueError):
    """Raised when a scenario YAML file is missing or unsafe/invalid."""


@dataclass(frozen=True)
class MissionDefinition:
    """Mission file configuration for a scenario."""

    path: str


@dataclass(frozen=True)
class TriggerDefinition:
    """Scenario trigger configuration."""

    mission_sequence: int


@dataclass(frozen=True)
class FaultDefinition:
    """Supported fault injection configuration."""

    type: str
    duration_seconds: float
    injected_fix_type: int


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


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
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


def _required_mapping(source: dict[str, Any], field_name: str) -> dict[str, Any]:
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


def _required_field(source: dict[str, Any], field_name: str, section_name: str) -> Any:
    """Return a required field from a section."""
    if field_name not in source:
        raise ScenarioValidationError(
            f"Missing required field {section_name}.{field_name}."
        )

    return source[field_name]


def _required_string(source: dict[str, Any], field_name: str, section_name: str) -> str:
    """Return a required non-empty string field."""
    value = _required_field(source, field_name, section_name)
    if not isinstance(value, str) or not value.strip():
        raise ScenarioValidationError(
            f"{section_name}.{field_name} must be a non-empty string."
        )

    return value.strip()


def _required_int(source: dict[str, Any], field_name: str, section_name: str) -> int:
    """Return a required integer field, rejecting booleans."""
    value = _required_field(source, field_name, section_name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ScenarioValidationError(f"{section_name}.{field_name} must be an integer.")

    return value


def _required_float(source: dict[str, Any], field_name: str, section_name: str) -> float:
    """Return a required numeric field, rejecting booleans."""
    value = _required_field(source, field_name, section_name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScenarioValidationError(f"{section_name}.{field_name} must be numeric.")

    return float(value)


def _required_bool(source: dict[str, Any], field_name: str, section_name: str) -> bool:
    """Return a required boolean field."""
    value = _required_field(source, field_name, section_name)
    if not isinstance(value, bool):
        raise ScenarioValidationError(f"{section_name}.{field_name} must be boolean.")

    return value


def load_scenario(path: str | Path) -> ScenarioDefinition:
    """Load and validate one trusted structured scenario YAML file."""
    data = _load_yaml_mapping(Path(path))

    requirement = _required_mapping(data, "requirement")
    mission = _required_mapping(data, "mission")
    trigger = _required_mapping(data, "trigger")
    fault = _required_mapping(data, "fault")
    acceptance = _required_mapping(data, "acceptance")

    requirement_id = _required_string(requirement, "id", "requirement")
    requirement_text = _required_string(requirement, "text", "requirement")
    mission_path = _required_string(mission, "path", "mission")

    mission_sequence = _required_int(trigger, "mission_sequence", "trigger")
    if mission_sequence < 0:
        raise ScenarioValidationError("trigger.mission_sequence must be non-negative.")

    fault_type = _required_string(fault, "type", "fault")
    if fault_type not in SUPPORTED_FAULT_TYPES:
        raise ScenarioValidationError(f"Unsupported fault type: {fault_type}.")

    duration_seconds = _required_float(fault, "duration_seconds", "fault")
    if duration_seconds <= 0:
        raise ScenarioValidationError("fault.duration_seconds must be greater than 0.")

    injected_fix_type = _required_int(fault, "injected_fix_type", "fault")
    if injected_fix_type < 0:
        raise ScenarioValidationError("fault.injected_fix_type must be non-negative.")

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
        trigger=TriggerDefinition(mission_sequence=mission_sequence),
        fault=FaultDefinition(
            type=fault_type,
            duration_seconds=duration_seconds,
            injected_fix_type=injected_fix_type,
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


def execute_scenario(
    connection: Any,
    scenario: ScenarioDefinition,
    takeoff_staging_altitude_m: float = 3.0,
    timeout_seconds: float = 30.0,
    *,
    progress_callback: Optional[Any] = None,
) -> Any:
    """Execute a validated scenario using only explicitly trusted primitives."""
    if scenario.fault.type != "gps_fix_loss":
        raise ScenarioValidationError(f"Unsupported fault type: {scenario.fault.type}.")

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
        outage_trigger_sequence=scenario.trigger.mission_sequence,
        injected_fix_type=scenario.fault.injected_fix_type,
        progress_callback=progress_callback,
    )
