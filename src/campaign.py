"""Advisory one-requirement campaign planning with deterministic capability gating."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, Sequence

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - dependency should be installed.
    yaml = None  # type: ignore[assignment]

try:
    from src.scenario import ScenarioDefinition, validate_scenario_data
except ModuleNotFoundError:  # pragma: no cover - direct script execution.
    from scenario import ScenarioDefinition, validate_scenario_data  # type: ignore[no-redef]


DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"

EXIT_CAMPAIGN_PROPOSED = 0
EXIT_INVALID_MODEL_OUTPUT = 3
EXIT_PROVIDER_FAILURE = 4

TRUSTED_MISSION_PATH = "scenarios/basic_auto_mission.waypoints"

EXECUTABLE = "EXECUTABLE"
BLOCKED = "BLOCKED"

VERIFICATION_CASE = "verification"
CHARACTERIZATION_CASE = "characterization"

DEFAULT_INJECTED_FIX_TYPE = 1
DEFAULT_DEGRADED_GPS_RECOVERY_FIX_TYPE = 2
TRUSTED_DEGRADED_GPS_FIX_TYPES = frozenset({DEFAULT_DEGRADED_GPS_RECOVERY_FIX_TYPE})
DEFAULT_GPS_LOSS_FIX_TYPE_BELOW = 3
DEFAULT_GPS_RECOVERY_FIX_TYPE_AT_LEAST = 3
DEFAULT_GPS_RECOVERY_SATELLITES_GREATER_THAN = 0

TRUSTED_FAULT_GPS_FIX_LOSS = "gps_fix_loss"
TRUSTED_FAULT_REPEATED_GPS_LOSS = "repeated_gps_loss"
TRUSTED_FAULT_DEGRADED_GPS_RECOVERY = "degraded_gps_recovery"
TRUSTED_TRIGGER_MISSION_SEQUENCE = "mission_sequence"

PROPOSED_TRIGGER_BETWEEN_WAYPOINTS = "between_waypoints"
PROPOSED_TRIGGER_WAYPOINT_TRANSITION = "waypoint_transition"
PROPOSED_TRIGGER_FLIGHT_PHASE = "flight_phase"
PROPOSED_TRIGGER_WAYPOINT_PROXIMITY = "waypoint_proximity"
PROPOSED_TRIGGER_ALTITUDE_CROSSING = "altitude_crossing"
PROPOSED_TRIGGER_ELAPSED_TIME = "elapsed_time"

PROPOSED_FAULT_REPEATED_GPS_LOSS = "repeated_gps_loss"
PROPOSED_FAULT_DEGRADED_GPS_RECOVERY = "degraded_gps_recovery"
PROPOSED_FAULT_GPS_SATELLITE_REDUCTION = "gps_satellite_reduction"
PROPOSED_FAULT_GPS_POSITION_OFFSET = "gps_position_offset"
PROPOSED_FAULT_STEADY_WIND = "steady_wind"
PROPOSED_FAULT_WIND_GUST = "wind_gust"
PROPOSED_FAULT_LOW_BATTERY = "low_battery"
PROPOSED_FAULT_BATTERY_VOLTAGE_DROP = "battery_voltage_drop"

SUPPORTED_FLIGHT_PHASES = frozenset({"takeoff", "climb", "cruise", "descent", "landing", "rtl"})
MAX_CAMPAIGN_CASES = 20

ACCEPTANCE_GPS_LOSS_OBSERVED = "gps_loss_observed"
ACCEPTANCE_GPS_RECOVERY = "gps_recovery"
ACCEPTANCE_REMAINED_ARMED = "remained_armed"
ACCEPTANCE_MISSION_PROGRESS_AFTER_RECOVERY = "mission_progress_after_recovery"
ACCEPTANCE_EVENTUAL_DISARM = "eventual_disarm"


class CampaignProviderError(RuntimeError):
    """Raised when a campaign planning provider cannot complete a request."""


class CampaignModelOutputValidationError(ValueError):
    """Raised when provider output does not match the expected campaign contract."""


class _IndentedSafeDumper(yaml.SafeDumper):
    """Safe YAML dumper that indents sequence items under mappings."""

    def increase_indent(self, flow=False, indentless=False):
        return super().increase_indent(flow, False)

@dataclass(frozen=True)
class TriggerProposal:
    """Structured trigger proposal from an advisory planner."""

    type: str
    mission_sequence: Optional[int] = None
    from_sequence: Optional[int] = None
    to_sequence: Optional[int] = None
    progress_fraction: Optional[float] = None
    phase: Optional[str] = None
    description: str = ""


@dataclass(frozen=True)
class FaultProposal:
    """Structured fault proposal from an advisory planner."""

    type: str
    duration_seconds: Optional[float] = None
    injected_fix_type: Optional[int] = None
    count: Optional[int] = None
    recovery_interval_seconds: Optional[float] = None
    degraded_fix_type: Optional[int] = None
    degraded_duration_seconds: Optional[float] = None
    description: str = ""


@dataclass(frozen=True)
class CapabilityRegistry:
    """Deterministic local registry of currently executable capabilities."""

    faults: frozenset[str]
    triggers: frozenset[str]
    acceptance: frozenset[str]


@dataclass(frozen=True)
class TestCaseProposal:
    """Immutable locally classified proposal for one campaign test case."""

    case_id: str
    title: str
    category: str
    trigger: TriggerProposal
    fault: FaultProposal
    acceptance_capabilities: tuple[str, ...]
    rationale: str = ""
    executable_status: str = BLOCKED
    missing_capabilities: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.category not in {VERIFICATION_CASE, CHARACTERIZATION_CASE}:
            raise ValueError("Test case category must be verification or characterization.")

        if self.executable_status not in {EXECUTABLE, BLOCKED}:
            raise ValueError("Executable status must be EXECUTABLE or BLOCKED.")

        if self.executable_status == EXECUTABLE and self.missing_capabilities:
            raise ValueError("Executable test cases cannot have missing capabilities.")

        if self.executable_status == BLOCKED and not self.missing_capabilities:
            raise ValueError("Blocked test cases must identify missing capabilities.")


@dataclass(frozen=True)
class CapabilityGap:
    """Summary of one missing capability across blocked campaign test cases."""

    capability: str
    count: int
    case_ids: tuple[str, ...]


@dataclass(frozen=True)
class CampaignDefinition:
    """Immutable advisory campaign proposal for exactly one requirement."""

    requirement_id: str
    requirement_text: str
    verification_cases: tuple[TestCaseProposal, ...]
    characterization_cases: tuple[TestCaseProposal, ...]
    capability_gaps: tuple[CapabilityGap, ...]

    def __post_init__(self) -> None:
        if not self.requirement_id.strip():
            raise ValueError("Campaign requirement_id must be non-empty.")

        if not self.requirement_text.strip():
            raise ValueError("Campaign requirement_text must be non-empty.")

        if not self.verification_cases and not self.characterization_cases:
            raise ValueError("Campaign must contain at least one test case.")

        for case in self.verification_cases:
            if case.category != VERIFICATION_CASE:
                raise ValueError("verification_cases may only contain verification cases.")

        for case in self.characterization_cases:
            if case.category != CHARACTERIZATION_CASE:
                raise ValueError(
                    "characterization_cases may only contain characterization cases."
                )


class CampaignPlanner(Protocol):
    """Provider-agnostic one-requirement campaign planner interface."""

    def generate(self, requirement_id: str, requirement_text: str) -> CampaignDefinition:
        """Generate an advisory campaign proposal without executing anything."""


DEFAULT_CAPABILITY_REGISTRY = CapabilityRegistry(
    faults=frozenset(
        {
            TRUSTED_FAULT_GPS_FIX_LOSS,
            TRUSTED_FAULT_REPEATED_GPS_LOSS,
            TRUSTED_FAULT_DEGRADED_GPS_RECOVERY,
        }
    ),
    triggers=frozenset(
        {
            TRUSTED_TRIGGER_MISSION_SEQUENCE,
            PROPOSED_TRIGGER_FLIGHT_PHASE,
            PROPOSED_TRIGGER_BETWEEN_WAYPOINTS,
            PROPOSED_TRIGGER_WAYPOINT_TRANSITION,
        }
    ),
    acceptance=frozenset(
        {
            ACCEPTANCE_GPS_LOSS_OBSERVED,
            ACCEPTANCE_GPS_RECOVERY,
            ACCEPTANCE_REMAINED_ARMED,
            ACCEPTANCE_MISSION_PROGRESS_AFTER_RECOVERY,
            ACCEPTANCE_EVENTUAL_DISARM,
        }
    ),
)


MODEL_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["test_cases"],
    "properties": {
        "test_cases": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "id",
                    "title",
                    "category",
                    "trigger",
                    "fault",
                    "acceptance",
                    "rationale",
                ],
                "properties": {
                    "id": {"type": "string"},
                    "title": {"type": "string"},
                    "category": {
                        "type": "string",
                        "enum": [VERIFICATION_CASE, CHARACTERIZATION_CASE],
                    },
                    "trigger": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [
                            "type",
                            "mission_sequence",
                            "from_sequence",
                            "to_sequence",
                            "progress_fraction",
                            "phase",
                            "description",
                        ],
                        "properties": {
                            "type": {"type": "string"},
                            "mission_sequence": {
                                "anyOf": [
                                    {"type": "integer", "minimum": 0},
                                    {"type": "null"},
                                ]
                            },
                            "from_sequence": {
                                "anyOf": [
                                    {"type": "integer", "minimum": 0},
                                    {"type": "null"},
                                ]
                            },
                            "to_sequence": {
                                "anyOf": [
                                    {"type": "integer", "minimum": 0},
                                    {"type": "null"},
                                ]
                            },
                            "progress_fraction": {
                                "anyOf": [
                                    {"type": "number", "minimum": 0, "maximum": 1},
                                    {"type": "null"},
                                ]
                            },
                            "phase": {
                                "anyOf": [
                                    {
                                        "type": "string",
                                        "enum": [
                                            "takeoff",
                                            "climb",
                                            "cruise",
                                            "descent",
                                            "landing",
                                            "rtl",
                                        ],
                                    },
                                    {"type": "null"},
                                ]
                            },
                            "description": {"type": "string"},
                        },
                    },
                    "fault": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [
                            "type",
                            "duration_seconds",
                            "injected_fix_type",
                            "count",
                            "recovery_interval_seconds",
                            "degraded_fix_type",
                            "degraded_duration_seconds",
                            "description",
                        ],
                        "properties": {
                            "type": {"type": "string"},
                            "duration_seconds": {
                                "anyOf": [
                                    {"type": "number", "exclusiveMinimum": 0},
                                    {"type": "null"},
                                ]
                            },
                            "injected_fix_type": {
                                "anyOf": [
                                    {"type": "integer", "minimum": 0},
                                    {"type": "null"},
                                ]
                            },
                            "count": {
                                "anyOf": [
                                    {"type": "integer", "minimum": 1},
                                    {"type": "null"},
                                ]
                            },
                            "recovery_interval_seconds": {
                                "anyOf": [
                                    {"type": "number", "minimum": 0},
                                    {"type": "null"},
                                ]
                            },
                            "degraded_fix_type": {
                                "anyOf": [
                                    {"type": "integer", "enum": [2]},
                                    {"type": "null"},
                                ]
                            },
                            "degraded_duration_seconds": {
                                "anyOf": [
                                    {"type": "number", "exclusiveMinimum": 0},
                                    {"type": "null"},
                                ]
                            },
                            "description": {"type": "string"},
                        },
                    },
                    "acceptance": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["capabilities"],
                        "properties": {
                            "capabilities": {
                                "type": "array",
                                "minItems": 1,
                                "items": {"type": "string"},
                            },
                        },
                    },
                    "rationale": {"type": "string"},
                },
            },
        }
    },
}


SYSTEM_INSTRUCTIONS = f"""You propose a human-review-only flight-test campaign for exactly ONE requirement.
You do not execute anything, command a vehicle, run a simulator, or determine PASS/FAIL.

Produce MULTIPLE test cases for the one requirement, separated into:
- verification cases: direct requirement verification attempts
- characterization cases: exploratory boundary, timing, and robustness characterization

For REQ-NAV-001-style GPS-loss requirements, useful cases may include:
- direct 5-second GPS loss verification
- mid-leg outage
- waypoint-transition outage
- takeoff/climb outage
- landing outage
- RTL outage
- longer-duration outage
- repeated outage
- degraded recovery

Represent intended semantics in structured type fields. Titles should be concise
human-readable labels, not full requirement restatements. Descriptions are
explanatory only and must never carry trigger, fault, or acceptance semantics
that are absent from structured fields.

Use these structured trigger types:
- mission_sequence for the executable case "after mission sequence N becomes active"
- flight_phase with phase=takeoff, climb, cruise, descent, landing, or rtl
- waypoint_transition for outage spanning a waypoint transition
- between_waypoints for true mid-leg semantics
- waypoint_proximity for distance-to-waypoint semantics
- altitude_crossing for altitude threshold semantics
- elapsed_time for time-since-start semantics

Use these structured fault types:
- gps_fix_loss for one GPS fix-loss outage
- repeated_gps_loss for repeated outages
- degraded_gps_recovery for degraded restoration behavior
- gps_satellite_reduction, gps_position_offset, steady_wind, wind_gust,
  low_battery, or battery_voltage_drop for those proposed concepts

Do not encode unsupported semantics only in title, rationale, or description.
For example, "during landing" must use trigger.type=flight_phase and
phase=landing; "during RTL" must use trigger.type=flight_phase and phase=rtl;
"spanning waypoint transition" must use trigger.type=waypoint_transition; true
mid-leg cases must use trigger.type=between_waypoints; repeated outages must use
fault.type=repeated_gps_loss; degraded restoration must use
fault.type=degraded_gps_recovery.

You may propose unsupported trigger or fault concepts if they are useful for
coverage, but do not mark them executable. Local deterministic code will classify
each case as EXECUTABLE or BLOCKED after your response.

Verification cases must directly preserve requirement values such as a specified
5-second outage duration. Characterization cases may explore shorter/longer
durations, phases, transitions, repeated outages, or degraded recovery, but must
remain categorized as characterization.

Current trusted executable capabilities are intentionally bounded:
faults:
- {TRUSTED_FAULT_GPS_FIX_LOSS}
- {TRUSTED_FAULT_REPEATED_GPS_LOSS}
- {TRUSTED_FAULT_DEGRADED_GPS_RECOVERY}

triggers:
- {TRUSTED_TRIGGER_MISSION_SEQUENCE}
- {PROPOSED_TRIGGER_FLIGHT_PHASE}
- {PROPOSED_TRIGGER_BETWEEN_WAYPOINTS}
- {PROPOSED_TRIGGER_WAYPOINT_TRANSITION}

acceptance capabilities:
- {ACCEPTANCE_GPS_LOSS_OBSERVED}
- {ACCEPTANCE_GPS_RECOVERY}
- {ACCEPTANCE_REMAINED_ARMED}
- {ACCEPTANCE_MISSION_PROGRESS_AFTER_RECOVERY}
- {ACCEPTANCE_EVENTUAL_DISARM}

Trusted mission context for selecting structured trigger fields:
- seq 0: home
- seq 1: takeoff
- seq 2: waypoint
- seq 3: waypoint
- seq 4: waypoint
- seq 5: RTL

For waypoint_transition, you MUST provide a concrete mission_sequence from the
trusted mission above. The mission_sequence represents entering the new waypoint;
prefer mission_sequence=3 for a mid-mission waypoint transition example. If you
cannot choose a concrete trusted transition, do not use waypoint_transition.

Do not invent simulator handlers, MAVLink commands, shell commands, code,
missions, or execution logic.

The requirement id and text are supplied by the caller and must be preserved by
the campaign wrapper. Your test-case proposals must not include executable
status, blocked status, PASS/FAIL, or final conclusions.
"""


_ALLOWED_MODEL_FIELDS = frozenset({"test_cases"})
_ALLOWED_CASE_FIELDS = frozenset(
    {"id", "title", "category", "trigger", "fault", "acceptance", "rationale"}
)
_ALLOWED_TRIGGER_FIELDS = frozenset(
    {
        "type",
        "mission_sequence",
        "from_sequence",
        "to_sequence",
        "progress_fraction",
        "phase",
        "description",
    }
)
_ALLOWED_FAULT_FIELDS = frozenset(
    {
        "type",
        "duration_seconds",
        "injected_fix_type",
        "count",
        "recovery_interval_seconds",
        "degraded_fix_type",
        "degraded_duration_seconds",
        "description",
    }
)
_ALLOWED_ACCEPTANCE_FIELDS = frozenset({"capabilities"})


def _reject_unknown_fields(
    source: Mapping[str, Any],
    allowed_fields: frozenset[str],
    section_name: str,
) -> None:
    """Reject fields outside the trusted campaign schema."""
    unknown_fields = sorted(set(source) - allowed_fields)
    if unknown_fields:
        joined_fields = ", ".join(unknown_fields)
        raise CampaignModelOutputValidationError(
            f"Unsupported field(s) in {section_name}: {joined_fields}."
        )


def _require_non_empty_string(value: Any, field_name: str) -> str:
    """Validate a non-empty string from untrusted model data."""
    if not isinstance(value, str) or not value.strip():
        raise CampaignModelOutputValidationError(
            f"{field_name} must be a non-empty string."
        )

    return value.strip()


def _optional_string(value: Any, field_name: str) -> str:
    """Validate an optional string from untrusted model data."""
    if value is None:
        return ""

    if not isinstance(value, str):
        raise CampaignModelOutputValidationError(f"{field_name} must be a string.")

    return value.strip()


def _optional_non_negative_int(value: Any, field_name: str) -> Optional[int]:
    """Validate an optional non-negative integer from untrusted model data."""
    if value is None:
        return None

    if isinstance(value, bool) or not isinstance(value, int):
        raise CampaignModelOutputValidationError(f"{field_name} must be an integer.")

    if value < 0:
        raise CampaignModelOutputValidationError(f"{field_name} must be non-negative.")

    return value


def _optional_non_negative_float(value: Any, field_name: str) -> Optional[float]:
    """Validate an optional non-negative number from untrusted model data."""
    if value is None:
        return None

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CampaignModelOutputValidationError(f"{field_name} must be numeric.")

    result = float(value)
    if result < 0:
        raise CampaignModelOutputValidationError(
            f"{field_name} must be non-negative."
        )

    return result


def _optional_positive_int(value: Any, field_name: str) -> Optional[int]:
    """Validate an optional positive integer from untrusted model data."""
    result = _optional_non_negative_int(value, field_name)
    if result is not None and result <= 0:
        raise CampaignModelOutputValidationError(f"{field_name} must be greater than 0.")

    return result


def _optional_positive_float(value: Any, field_name: str) -> Optional[float]:
    """Validate an optional positive number from untrusted model data."""
    if value is None:
        return None

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CampaignModelOutputValidationError(f"{field_name} must be numeric.")

    result = float(value)
    if result <= 0:
        raise CampaignModelOutputValidationError(
            f"{field_name} must be greater than 0."
        )

    return result


def _optional_fraction(value: Any, field_name: str) -> Optional[float]:
    """Validate an optional normalized fraction."""
    if value is None:
        return None

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CampaignModelOutputValidationError(f"{field_name} must be numeric.")

    result = float(value)
    if not 0.0 <= result <= 1.0:
        raise CampaignModelOutputValidationError(
            f"{field_name} must be between 0 and 1."
        )

    return result


def _require_string_tuple(value: Any, field_name: str) -> tuple[str, ...]:
    """Validate a non-empty list of non-empty strings."""
    if not isinstance(value, list) or not value:
        raise CampaignModelOutputValidationError(
            f"{field_name} must be a non-empty list."
        )

    strings = tuple(_require_non_empty_string(item, field_name) for item in value)
    if len(set(strings)) != len(strings):
        raise CampaignModelOutputValidationError(
            f"{field_name} must not contain duplicates."
        )

    return strings


def _require_mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    """Validate an object from untrusted model data."""
    if not isinstance(value, Mapping):
        raise CampaignModelOutputValidationError(f"{field_name} must be an object.")

    return value


def _extract_response_text(response: Any) -> str:
    """Extract JSON text from an OpenAI Responses API result."""
    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text

    output = getattr(response, "output", None)
    if isinstance(output, list):
        for item in output:
            content = getattr(item, "content", None)
            if isinstance(content, list):
                for content_item in content:
                    text = getattr(content_item, "text", None)
                    if isinstance(text, str) and text.strip():
                        return text

    raise CampaignModelOutputValidationError(
        "Provider response did not contain JSON text."
    )


def _loads_model_json(response_text: str) -> Mapping[str, Any]:
    """Parse a model JSON response as a mapping."""
    try:
        loaded = json.loads(response_text)
    except json.JSONDecodeError as exc:
        raise CampaignModelOutputValidationError(
            f"Provider response was not valid JSON: {exc}"
        ) from exc

    if not isinstance(loaded, Mapping):
        raise CampaignModelOutputValidationError("Provider response must be a JSON object.")

    return loaded


def _load_model_data_from_input_json(path: str | Path) -> Mapping[str, Any]:
    """Load externally generated advisory model JSON without provider access."""
    input_path = Path(path)
    try:
        response_text = input_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CampaignModelOutputValidationError(
            f"Could not read input JSON file {input_path}: {exc}"
        ) from exc

    return _loads_model_json(response_text)


@lru_cache(maxsize=8)
def _mission_sequences(mission_path: str) -> frozenset[int]:
    """Return sequence numbers present in a QGC WPL mission file."""
    path = Path(mission_path)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return frozenset()

    sequences: set[int] = set()
    for line in lines[1:]:
        stripped = line.strip()
        if not stripped:
            continue

        fields = stripped.split()
        if not fields:
            continue

        try:
            sequences.add(int(fields[0]))
        except ValueError:
            continue

    return frozenset(sequences)


def _mission_sequence_exists(mission_sequence: int, mission_path: str) -> bool:
    """Return whether a mission sequence is present in the trusted mission file."""
    return mission_sequence in _mission_sequences(mission_path)


def _missing_trigger_capability(trigger_type: str) -> str:
    """Normalize a missing trigger capability label."""
    return f"{trigger_type} trigger"


def _missing_fault_capability(fault_type: str) -> str:
    """Normalize a missing fault capability label."""
    return f"{fault_type} fault"


def _missing_acceptance_capability(capability: str) -> str:
    """Normalize a missing acceptance capability label."""
    return f"{capability} acceptance"


def _case_missing_capabilities(
    case: TestCaseProposal,
    registry: CapabilityRegistry,
    *,
    mission_path: str = TRUSTED_MISSION_PATH,
) -> tuple[str, ...]:
    """Classify one test case against structured fields and local capabilities."""
    missing: list[str] = []

    if case.trigger.type not in registry.triggers:
        missing.append(_missing_trigger_capability(case.trigger.type))
    elif case.trigger.type == TRUSTED_TRIGGER_MISSION_SEQUENCE:
        if case.trigger.mission_sequence is None:
            missing.append("mission_sequence value")
        elif not _mission_sequence_exists(case.trigger.mission_sequence, mission_path):
            missing.append("mission_sequence_not_present")
    elif case.trigger.type == PROPOSED_TRIGGER_FLIGHT_PHASE:
        if case.trigger.phase not in SUPPORTED_FLIGHT_PHASES:
            missing.append("supported flight_phase value")
    elif case.trigger.type == PROPOSED_TRIGGER_BETWEEN_WAYPOINTS:
        if case.trigger.from_sequence is None:
            missing.append("between_waypoints from_sequence")
        if case.trigger.to_sequence is None:
            missing.append("between_waypoints to_sequence")
        if case.trigger.progress_fraction is None:
            missing.append("between_waypoints progress_fraction")
        if (
            case.trigger.from_sequence is not None
            and not _mission_sequence_exists(case.trigger.from_sequence, mission_path)
        ):
            missing.append("from_sequence_not_present")
        if (
            case.trigger.to_sequence is not None
            and not _mission_sequence_exists(case.trigger.to_sequence, mission_path)
        ):
            missing.append("to_sequence_not_present")
    elif case.trigger.type == PROPOSED_TRIGGER_WAYPOINT_TRANSITION:
        if case.trigger.mission_sequence is None:
            missing.append("waypoint_transition mission_sequence")
        elif not _mission_sequence_exists(case.trigger.mission_sequence, mission_path):
            missing.append("mission_sequence_not_present")

    if case.fault.type not in registry.faults:
        missing.append(_missing_fault_capability(case.fault.type))
    elif case.fault.type == TRUSTED_FAULT_GPS_FIX_LOSS:
        if case.fault.duration_seconds is None:
            missing.append("gps_fix_loss duration_seconds")
    elif case.fault.type == TRUSTED_FAULT_REPEATED_GPS_LOSS:
        if case.fault.duration_seconds is None:
            missing.append("repeated_gps_loss duration_seconds")
        if case.fault.count is None:
            missing.append("repeated_gps_loss count")
        if case.fault.recovery_interval_seconds is None:
            missing.append("repeated_gps_loss recovery_interval_seconds")
    elif case.fault.type == TRUSTED_FAULT_DEGRADED_GPS_RECOVERY:
        if case.fault.duration_seconds is None:
            missing.append("degraded_gps_recovery duration_seconds")
        if case.fault.degraded_fix_type not in TRUSTED_DEGRADED_GPS_FIX_TYPES:
            missing.append("degraded_gps_recovery degraded_fix_type")
        if case.fault.degraded_duration_seconds is None:
            missing.append("degraded_gps_recovery degraded_duration_seconds")

    if not case.acceptance_capabilities:
        missing.append("trusted acceptance capability")

    for capability in case.acceptance_capabilities:
        if capability not in registry.acceptance:
            missing.append(_missing_acceptance_capability(capability))

    return tuple(dict.fromkeys(missing))


def classify_test_case(
    case: TestCaseProposal,
    registry: CapabilityRegistry = DEFAULT_CAPABILITY_REGISTRY,
    *,
    mission_path: str = TRUSTED_MISSION_PATH,
) -> TestCaseProposal:
    """Return a copy of a proposal with local EXECUTABLE/BLOCKED classification."""
    missing_capabilities = _case_missing_capabilities(
        case,
        registry,
        mission_path=mission_path,
    )
    if missing_capabilities:
        return replace(
            case,
            executable_status=BLOCKED,
            missing_capabilities=missing_capabilities,
        )

    return replace(case, executable_status=EXECUTABLE, missing_capabilities=())


def summarize_capability_gaps(
    campaign_or_cases: CampaignDefinition | Sequence[TestCaseProposal],
) -> tuple[CapabilityGap, ...]:
    """Summarize missing capabilities across blocked cases."""
    if isinstance(campaign_or_cases, CampaignDefinition):
        cases = (
            campaign_or_cases.verification_cases
            + campaign_or_cases.characterization_cases
        )
    else:
        cases = tuple(campaign_or_cases)

    case_ids_by_capability: dict[str, list[str]] = {}
    for case in cases:
        for capability in case.missing_capabilities:
            case_ids_by_capability.setdefault(capability, []).append(case.case_id)

    return tuple(
        CapabilityGap(
            capability=capability,
            count=len(case_ids),
            case_ids=tuple(case_ids),
        )
        for capability, case_ids in sorted(
            case_ids_by_capability.items(),
            key=lambda item: (-len(item[1]), item[0]),
        )
    )


def _trigger_from_model_data(data: Any, field_name: str) -> TriggerProposal:
    """Build a trigger proposal from untrusted model data."""
    mapping = _require_mapping(data, field_name)
    _reject_unknown_fields(mapping, _ALLOWED_TRIGGER_FIELDS, field_name)
    phase = _optional_string(mapping.get("phase"), f"{field_name}.phase")
    if phase and phase not in SUPPORTED_FLIGHT_PHASES:
        raise CampaignModelOutputValidationError(
            f"{field_name}.phase must be a supported flight phase."
        )

    return TriggerProposal(
        type=_require_non_empty_string(mapping.get("type"), f"{field_name}.type"),
        mission_sequence=_optional_non_negative_int(
            mapping.get("mission_sequence"),
            f"{field_name}.mission_sequence",
        ),
        from_sequence=_optional_non_negative_int(
            mapping.get("from_sequence"),
            f"{field_name}.from_sequence",
        ),
        to_sequence=_optional_non_negative_int(
            mapping.get("to_sequence"),
            f"{field_name}.to_sequence",
        ),
        progress_fraction=_optional_fraction(
            mapping.get("progress_fraction"),
            f"{field_name}.progress_fraction",
        ),
        phase=phase or None,
        description=_optional_string(
            mapping.get("description"),
            f"{field_name}.description",
        ),
    )


def _fault_from_model_data(data: Any, field_name: str) -> FaultProposal:
    """Build a fault proposal from untrusted model data."""
    mapping = _require_mapping(data, field_name)
    _reject_unknown_fields(mapping, _ALLOWED_FAULT_FIELDS, field_name)
    return FaultProposal(
        type=_require_non_empty_string(mapping.get("type"), f"{field_name}.type"),
        duration_seconds=_optional_positive_float(
            mapping.get("duration_seconds"),
            f"{field_name}.duration_seconds",
        ),
        injected_fix_type=_optional_non_negative_int(
            mapping.get("injected_fix_type"),
            f"{field_name}.injected_fix_type",
        ),
        count=_optional_positive_int(
            mapping.get("count"),
            f"{field_name}.count",
        ),
        recovery_interval_seconds=_optional_non_negative_float(
            mapping.get("recovery_interval_seconds"),
            f"{field_name}.recovery_interval_seconds",
        ),
        degraded_fix_type=_optional_non_negative_int(
            mapping.get("degraded_fix_type"),
            f"{field_name}.degraded_fix_type",
        ),
        degraded_duration_seconds=_optional_positive_float(
            mapping.get("degraded_duration_seconds"),
            f"{field_name}.degraded_duration_seconds",
        ),
        description=_optional_string(
            mapping.get("description"),
            f"{field_name}.description",
        ),
    )


def _case_from_model_data(
    data: Any,
    index: int,
    registry: CapabilityRegistry,
    *,
    mission_path: str,
) -> TestCaseProposal:
    """Build and locally classify one test-case proposal from untrusted model data."""
    field_name = f"test_cases[{index}]"
    mapping = _require_mapping(data, field_name)
    _reject_unknown_fields(mapping, _ALLOWED_CASE_FIELDS, field_name)

    category = _require_non_empty_string(mapping.get("category"), f"{field_name}.category")
    if category not in {VERIFICATION_CASE, CHARACTERIZATION_CASE}:
        raise CampaignModelOutputValidationError(
            f"{field_name}.category must be verification or characterization."
        )

    acceptance = _require_mapping(mapping.get("acceptance"), f"{field_name}.acceptance")
    _reject_unknown_fields(
        acceptance,
        _ALLOWED_ACCEPTANCE_FIELDS,
        f"{field_name}.acceptance",
    )

    raw_case = TestCaseProposal(
        case_id=_require_non_empty_string(mapping.get("id"), f"{field_name}.id"),
        title=_require_non_empty_string(mapping.get("title"), f"{field_name}.title"),
        category=category,
        trigger=_trigger_from_model_data(mapping.get("trigger"), f"{field_name}.trigger"),
        fault=_fault_from_model_data(mapping.get("fault"), f"{field_name}.fault"),
        acceptance_capabilities=_require_string_tuple(
            acceptance.get("capabilities"),
            f"{field_name}.acceptance.capabilities",
        ),
        rationale=_optional_string(mapping.get("rationale"), f"{field_name}.rationale"),
        executable_status=BLOCKED,
        missing_capabilities=("unclassified",),
    )
    return classify_test_case(raw_case, registry, mission_path=mission_path)


def build_campaign_definition_from_model_data(
    requirement_id: str,
    requirement_text: str,
    model_data: Mapping[str, Any],
    *,
    registry: CapabilityRegistry = DEFAULT_CAPABILITY_REGISTRY,
    mission_path: str = TRUSTED_MISSION_PATH,
) -> CampaignDefinition:
    """Validate untrusted provider data and locally classify proposed test cases."""
    if not isinstance(model_data, Mapping):
        raise CampaignModelOutputValidationError("Model output must be a mapping.")

    _reject_unknown_fields(model_data, _ALLOWED_MODEL_FIELDS, "model output")

    requirement_id = _require_non_empty_string(requirement_id, "requirement_id")
    requirement_text = _require_non_empty_string(requirement_text, "requirement_text")

    raw_cases = model_data.get("test_cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise CampaignModelOutputValidationError(
            "Model output must include a non-empty test_cases list."
        )

    if len(raw_cases) > MAX_CAMPAIGN_CASES:
        raise CampaignModelOutputValidationError(
            f"Campaign may contain at most {MAX_CAMPAIGN_CASES} test cases."
        )

    cases = tuple(
        _case_from_model_data(
            raw_case,
            index,
            registry,
            mission_path=mission_path,
        )
        for index, raw_case in enumerate(raw_cases)
    )

    case_ids = [case.case_id for case in cases]
    if len(set(case_ids)) != len(case_ids):
        raise CampaignModelOutputValidationError("Test case ids must be unique.")

    verification_cases = tuple(
        case for case in cases if case.category == VERIFICATION_CASE
    )
    characterization_cases = tuple(
        case for case in cases if case.category == CHARACTERIZATION_CASE
    )

    return CampaignDefinition(
        requirement_id=requirement_id,
        requirement_text=requirement_text,
        verification_cases=verification_cases,
        characterization_cases=characterization_cases,
        capability_gaps=summarize_capability_gaps(cases),
    )


def executable_case_to_scenario(
    case: TestCaseProposal,
    requirement_id: str,
    requirement_text: str,
    *,
    mission_path: str = TRUSTED_MISSION_PATH,
) -> ScenarioDefinition:
    """Convert one executable gps_fix_loss + mission_sequence case to a scenario."""
    if case.executable_status != EXECUTABLE:
        raise ValueError("Only EXECUTABLE test cases can be converted to scenarios.")

    missing_capabilities = _case_missing_capabilities(
        case,
        DEFAULT_CAPABILITY_REGISTRY,
        mission_path=mission_path,
    )
    if missing_capabilities:
        joined = ", ".join(missing_capabilities)
        raise ValueError(f"Case is not executable with current capabilities: {joined}.")

    if case.trigger.type == TRUSTED_TRIGGER_MISSION_SEQUENCE:
        if case.trigger.mission_sequence is None:
            raise ValueError("Executable mission_sequence cases require mission_sequence.")
        trigger_data = {
            "type": TRUSTED_TRIGGER_MISSION_SEQUENCE,
            "mission_sequence": case.trigger.mission_sequence,
        }
    elif case.trigger.type == PROPOSED_TRIGGER_FLIGHT_PHASE:
        if case.trigger.phase is None:
            raise ValueError("Executable flight_phase cases require phase.")
        trigger_data = {
            "type": PROPOSED_TRIGGER_FLIGHT_PHASE,
            "phase": case.trigger.phase,
        }
    elif case.trigger.type == PROPOSED_TRIGGER_BETWEEN_WAYPOINTS:
        if (
            case.trigger.from_sequence is None
            or case.trigger.to_sequence is None
            or case.trigger.progress_fraction is None
        ):
            raise ValueError(
                "Executable between_waypoints cases require from_sequence, "
                "to_sequence, and progress_fraction."
            )
        trigger_data = {
            "type": PROPOSED_TRIGGER_BETWEEN_WAYPOINTS,
            "from_sequence": case.trigger.from_sequence,
            "to_sequence": case.trigger.to_sequence,
            "progress_fraction": case.trigger.progress_fraction,
        }
    elif case.trigger.type == PROPOSED_TRIGGER_WAYPOINT_TRANSITION:
        if case.trigger.mission_sequence is None:
            raise ValueError(
                "Executable waypoint_transition cases require mission_sequence."
            )
        trigger_data = {
            "type": PROPOSED_TRIGGER_WAYPOINT_TRANSITION,
            "mission_sequence": case.trigger.mission_sequence,
        }
    else:
        raise ValueError(f"Unsupported executable trigger type: {case.trigger.type}.")

    if case.fault.duration_seconds is None:
        raise ValueError("Executable GPS fault cases require duration_seconds.")

    if case.fault.type == TRUSTED_FAULT_GPS_FIX_LOSS:
        injected_fix_type = (
            case.fault.injected_fix_type
            if case.fault.injected_fix_type is not None
            else DEFAULT_INJECTED_FIX_TYPE
        )
        fault_data = {
            "type": TRUSTED_FAULT_GPS_FIX_LOSS,
            "duration_seconds": case.fault.duration_seconds,
            "injected_fix_type": injected_fix_type,
        }
    elif case.fault.type == TRUSTED_FAULT_REPEATED_GPS_LOSS:
        if case.fault.count is None:
            raise ValueError("Executable repeated_gps_loss cases require count.")
        if case.fault.recovery_interval_seconds is None:
            raise ValueError(
                "Executable repeated_gps_loss cases require recovery_interval_seconds."
            )
        fault_data = {
            "type": TRUSTED_FAULT_REPEATED_GPS_LOSS,
            "duration_seconds": case.fault.duration_seconds,
            "count": case.fault.count,
            "recovery_interval_seconds": case.fault.recovery_interval_seconds,
        }
    elif case.fault.type == TRUSTED_FAULT_DEGRADED_GPS_RECOVERY:
        if case.fault.degraded_fix_type is None:
            raise ValueError(
                "Executable degraded_gps_recovery cases require degraded_fix_type."
            )
        if case.fault.degraded_duration_seconds is None:
            raise ValueError(
                "Executable degraded_gps_recovery cases require degraded_duration_seconds."
            )
        fault_data = {
            "type": TRUSTED_FAULT_DEGRADED_GPS_RECOVERY,
            "duration_seconds": case.fault.duration_seconds,
            "degraded_fix_type": case.fault.degraded_fix_type,
            "degraded_duration_seconds": case.fault.degraded_duration_seconds,
        }
    else:
        raise ValueError(f"Unsupported executable fault type: {case.fault.type}.")

    acceptance_capabilities = set(case.acceptance_capabilities)
    scenario_data = {
        "requirement": {
            "id": requirement_id,
            "text": requirement_text,
        },
        "mission": {
            "path": mission_path,
        },
        "trigger": trigger_data,
        "fault": fault_data,
        "acceptance": {
            "gps_loss_fix_type_below": DEFAULT_GPS_LOSS_FIX_TYPE_BELOW,
            "gps_recovery_fix_type_at_least": (
                DEFAULT_GPS_RECOVERY_FIX_TYPE_AT_LEAST
            ),
            "gps_recovery_satellites_greater_than": (
                DEFAULT_GPS_RECOVERY_SATELLITES_GREATER_THAN
            ),
            "require_remained_armed": (
                ACCEPTANCE_REMAINED_ARMED in acceptance_capabilities
            ),
            "require_mission_progress_after_recovery": (
                ACCEPTANCE_MISSION_PROGRESS_AFTER_RECOVERY in acceptance_capabilities
            ),
            "require_eventual_disarm": (
                ACCEPTANCE_EVENTUAL_DISARM in acceptance_capabilities
            ),
        },
    }
    return validate_scenario_data(scenario_data)


def _without_none(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """Return a plain dict with keys whose values are not None."""
    return {key: value for key, value in mapping.items() if value is not None}


def _trigger_to_review_mapping(trigger: TriggerProposal) -> dict[str, Any]:
    """Convert structured trigger fields to concise human-review YAML data."""
    return _without_none(
        {
            "type": trigger.type,
            "mission_sequence": trigger.mission_sequence,
            "from_sequence": trigger.from_sequence,
            "to_sequence": trigger.to_sequence,
            "progress_fraction": trigger.progress_fraction,
            "phase": trigger.phase,
        }
    )


def _fault_to_review_mapping(fault: FaultProposal) -> dict[str, Any]:
    """Convert structured fault fields to concise human-review YAML data."""
    count = fault.count
    if count is None and fault.type == TRUSTED_FAULT_GPS_FIX_LOSS:
        count = 1

    return _without_none(
        {
            "type": fault.type,
            "duration_seconds": fault.duration_seconds,
            "injected_fix_type": fault.injected_fix_type,
            "count": count,
            "recovery_interval_seconds": fault.recovery_interval_seconds,
            "degraded_fix_type": fault.degraded_fix_type,
            "degraded_duration_seconds": fault.degraded_duration_seconds,
        }
    )


def _case_to_review_mapping(case: TestCaseProposal) -> dict[str, Any]:
    """Convert a classified test-case proposal to a YAML test card."""
    case_mapping: dict[str, Any] = {
        "id": case.case_id,
        "title": case.title,
        "status": case.executable_status,
    }

    if case.missing_capabilities:
        case_mapping["blocked_by"] = list(case.missing_capabilities)

    if case.rationale:
        case_mapping["intent"] = {"rationale": case.rationale}

    case_mapping.update(
        {
            "trigger": _trigger_to_review_mapping(case.trigger),
            "fault": _fault_to_review_mapping(case.fault),
            "acceptance": list(case.acceptance_capabilities),
        }
    )
    return case_mapping


def campaign_to_review_mapping(campaign: CampaignDefinition) -> dict[str, Any]:
    """Build a clean YAML-friendly campaign mapping intended for human review."""
    cases = campaign.verification_cases + campaign.characterization_cases
    executable_count = sum(1 for case in cases if case.executable_status == EXECUTABLE)
    blocked_count = sum(1 for case in cases if case.executable_status == BLOCKED)

    return {
        "campaign": {
            "requirement_id": campaign.requirement_id,
            "requirement_text": campaign.requirement_text,
            "summary": {
                "total_cases": len(cases),
                "executable": executable_count,
                "blocked": blocked_count,
            },
            "human_review_required": True,
            "executed": False,
        },
        "verification_cases": [
            _case_to_review_mapping(case) for case in campaign.verification_cases
        ],
        "characterization_cases": [
            _case_to_review_mapping(case) for case in campaign.characterization_cases
        ],
        "capability_backlog": [
            {
                "capability": gap.capability,
                "unlocks_cases": gap.count,
                "cases": list(gap.case_ids),
            }
            for gap in campaign.capability_gaps
        ],
    }


def _separate_campaign_review_yaml(yaml_text: str) -> str:
    """Insert visual spacing between review sections and test cards."""
    top_level_sections = {
        "verification_cases:",
        "characterization_cases:",
        "capability_backlog:",
    }
    separated_lines: list[str] = []

    for line in yaml_text.splitlines():
        if (
            separated_lines
            and line in top_level_sections
            and separated_lines[-1] != ""
        ):
            separated_lines.append("")

        if (
            separated_lines
            and (line.startswith("  - id:") or line.startswith("  - capability:"))
            and separated_lines[-1] != ""
        ):
            separated_lines.append("")

        separated_lines.append(line)

    return "\n".join(separated_lines) + "\n"


def _dump_campaign_review_yaml(review_mapping: Mapping[str, Any]) -> str:
    """Serialize review YAML safely with readable width and card spacing."""
    if yaml is None:
        raise CampaignProviderError("PyYAML is required to write campaign proposals.")

    yaml_text = yaml.dump(
        dict(review_mapping),
        Dumper=_IndentedSafeDumper,
        sort_keys=False,
        allow_unicode=True,
        width=96,
    )

    return _separate_campaign_review_yaml(yaml_text)


def write_proposed_campaign(
    campaign: CampaignDefinition,
    output_path: str | Path,
    *,
    overwrite: bool = False,
) -> None:
    """Write a validated advisory campaign proposal as YAML for human review."""
    if yaml is None:
        raise CampaignProviderError("PyYAML is required to write campaign proposals.")

    path = Path(output_path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing campaign proposal: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        _dump_campaign_review_yaml(campaign_to_review_mapping(campaign)),
        encoding="utf-8",
    )


class OpenAICampaignPlanner:
    """OpenAI-backed implementation of the advisory CampaignPlanner interface."""

    def __init__(
        self,
        *,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        client_factory: Optional[Any] = None,
        registry: CapabilityRegistry = DEFAULT_CAPABILITY_REGISTRY,
    ) -> None:
        self.model = model or os.environ.get("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        self.registry = registry
        if not self.api_key:
            raise CampaignProviderError("OPENAI_API_KEY is required.")

        if client_factory is None:
            try:
                from openai import OpenAI
            except ModuleNotFoundError as exc:
                raise CampaignProviderError(
                    "The openai package is required for OpenAI campaign planning."
                ) from exc

            client_factory = OpenAI

        self._client = client_factory(api_key=self.api_key)

    def generate(self, requirement_id: str, requirement_text: str) -> CampaignDefinition:
        """Generate a campaign proposal using OpenAI structured output."""
        user_input = (
            f"Requirement ID: {requirement_id}\n\n"
            f"Requirement text:\n{requirement_text}\n\n"
            "Trusted mission summary:\n"
            "seq 0: home\n"
            "seq 1: takeoff\n"
            "seq 2: waypoint\n"
            "seq 3: waypoint\n"
            "seq 4: waypoint\n"
            "seq 5: RTL"
        )

        try:
            response = self._client.responses.create(
                model=self.model,
                input=[
                    {"role": "system", "content": SYSTEM_INSTRUCTIONS},
                    {"role": "user", "content": user_input},
                ],
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "campaign_generation_result",
                        "schema": MODEL_RESPONSE_SCHEMA,
                        "strict": True,
                    }
                },
            )
        except Exception as exc:  # pragma: no cover - exercised with fake client in tests.
            raise CampaignProviderError(f"OpenAI campaign planning failed: {exc}") from exc

        model_data = _loads_model_json(_extract_response_text(response))
        return build_campaign_definition_from_model_data(
            requirement_id,
            requirement_text,
            model_data,
            registry=self.registry,
        )


def _build_parser() -> argparse.ArgumentParser:
    """Build the advisory campaign planning CLI parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate a human-review-only campaign proposal from one requirement."
        )
    )
    parser.add_argument("--requirement-id", required=True)
    parser.add_argument("--requirement-text", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--input-json",
        default=None,
        help=(
            "Read an externally generated advisory campaign JSON proposal from PATH "
            "instead of calling a provider."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def format_trigger(trigger: TriggerProposal) -> str:
    """Format structured trigger fields for engineering review."""
    if trigger.type == TRUSTED_TRIGGER_MISSION_SEQUENCE:
        return f"{trigger.type} = {trigger.mission_sequence}"

    if trigger.type == PROPOSED_TRIGGER_FLIGHT_PHASE:
        return f"{trigger.type} = {trigger.phase}"

    if trigger.type == PROPOSED_TRIGGER_BETWEEN_WAYPOINTS:
        return (
            f"{trigger.type} from sequence {trigger.from_sequence} "
            f"to {trigger.to_sequence} at fraction {trigger.progress_fraction}"
        )

    if trigger.type == PROPOSED_TRIGGER_WAYPOINT_TRANSITION:
        return f"{trigger.type} at sequence {trigger.mission_sequence}"

    return trigger.type


def format_fault(fault: FaultProposal) -> str:
    """Format structured fault fields for engineering review."""
    parts = [fault.type]
    if fault.duration_seconds is not None:
        parts.append(f"duration = {fault.duration_seconds} s")
    if fault.count is not None:
        parts.append(f"count = {fault.count}")
    if fault.recovery_interval_seconds is not None:
        parts.append(f"recovery interval = {fault.recovery_interval_seconds} s")
    if fault.degraded_fix_type is not None:
        parts.append(f"degraded fix type = {fault.degraded_fix_type}")
    if fault.degraded_duration_seconds is not None:
        parts.append(f"degraded recovery = {fault.degraded_duration_seconds} s")
    return ", ".join(parts)


def _print_case(case: TestCaseProposal, prefix: str, index: int) -> None:
    """Print one classified case in a concise review format."""
    print(f"{prefix}{index} — {case.title}")
    print(f"  Status: {case.executable_status}")
    if case.missing_capabilities:
        print("  Missing:")
        for capability in case.missing_capabilities:
            print(f"    - {capability}")
    print(f"  Trigger: {format_trigger(case.trigger)}")
    print(f"  Fault: {format_fault(case.fault)}")
    if case.acceptance_capabilities:
        print(f"  Acceptance: {', '.join(case.acceptance_capabilities)}")
    if case.rationale:
        print(f"  Why: {case.rationale}")
    print()


def _print_case_group(title: str, prefix: str, cases: Sequence[TestCaseProposal]) -> None:
    """Print a group of verification or characterization cases."""
    print(title)
    print()
    for index, case in enumerate(cases, start=1):
        _print_case(case, prefix, index)


def _print_campaign_summary(
    campaign: CampaignDefinition,
    output_path: str | Path,
) -> None:
    """Print a human-review-oriented campaign summary."""
    cases = campaign.verification_cases + campaign.characterization_cases
    executable_count = sum(1 for case in cases if case.executable_status == EXECUTABLE)
    blocked_count = sum(1 for case in cases if case.executable_status == BLOCKED)

    print(f"Requirement: {campaign.requirement_id}")
    print(campaign.requirement_text)
    print()
    _print_case_group("VERIFICATION CASES", "V", campaign.verification_cases)
    _print_case_group(
        "CHARACTERIZATION CASES",
        "C",
        campaign.characterization_cases,
    )

    if campaign.capability_gaps:
        print("CAPABILITY BACKLOG")
        print()
        for gap in campaign.capability_gaps:
            print(f"  {gap.capability:<32} unlocks {gap.count} case(s)")
        print()

    print("SUMMARY")
    print()
    print(f"  Total cases: {len(cases)}")
    print(f"  Executable now: {executable_count}")
    print(f"  Blocked: {blocked_count}")
    print()
    print("Proposal saved:")
    print(f"  {output_path}")
    print()
    print("NOT EXECUTED")
    print("Human review is required.")


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    planner: Optional[CampaignPlanner] = None,
) -> int:
    """Run the advisory campaign planning CLI without executing scenarios."""
    args = _build_parser().parse_args(argv)

    try:
        if args.input_json is not None:
            campaign = build_campaign_definition_from_model_data(
                args.requirement_id,
                args.requirement_text,
                _load_model_data_from_input_json(args.input_json),
            )
        else:
            active_planner = planner or OpenAICampaignPlanner(model=args.model)
            campaign = active_planner.generate(args.requirement_id, args.requirement_text)

        write_proposed_campaign(campaign, args.output, overwrite=args.overwrite)
        _print_campaign_summary(campaign, args.output)
        return EXIT_CAMPAIGN_PROPOSED

    except (
        CampaignModelOutputValidationError,
        FileExistsError,
        ValueError,
    ) as exc:
        print(f"Invalid campaign proposal / validation failure: {exc}")
        return EXIT_INVALID_MODEL_OUTPUT
    except CampaignProviderError as exc:
        print(f"Provider/API failure: {exc}")
        return EXIT_PROVIDER_FAILURE


if __name__ == "__main__":
    raise SystemExit(main())
