"""Advisory natural-language requirement to structured scenario proposal generation."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, Sequence

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - dependency should be installed.
    yaml = None  # type: ignore[assignment]

try:
    from src.scenario import ScenarioDefinition, ScenarioValidationError
    from src.scenario import validate_scenario_data
except ModuleNotFoundError:  # pragma: no cover - direct script execution.
    from scenario import ScenarioDefinition, ScenarioValidationError  # type: ignore[no-redef]
    from scenario import validate_scenario_data  # type: ignore[no-redef]


DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"

EXIT_PROPOSAL_GENERATED = 0
EXIT_UNSUPPORTED = 2
EXIT_INVALID_MODEL_OUTPUT = 3
EXIT_PROVIDER_FAILURE = 4

TRUSTED_MISSION_PATH = "scenarios/basic_auto_mission.waypoints"
DEFAULT_TRIGGER_SEQUENCE = 2
DEFAULT_INJECTED_FIX_TYPE = 1
DEFAULT_GPS_LOSS_FIX_TYPE_BELOW = 3
DEFAULT_GPS_RECOVERY_FIX_TYPE_AT_LEAST = 3
DEFAULT_GPS_RECOVERY_SATELLITES_GREATER_THAN = 0


class GenerationProviderError(RuntimeError):
    """Raised when the scenario generation provider cannot complete a request."""


class ModelOutputValidationError(ValueError):
    """Raised when provider output does not match the expected response contract."""


@dataclass(frozen=True)
class UnsupportedRequirement:
    """Explanation for a requirement that cannot use current trusted primitives."""

    reason: str
    required_capability: str


@dataclass(frozen=True)
class GenerationResult:
    """Provider-agnostic scenario generation result."""

    supported: bool
    scenario: Optional[ScenarioDefinition] = None
    unsupported: Optional[UnsupportedRequirement] = None

    def __post_init__(self) -> None:
        populated_count = int(self.scenario is not None) + int(self.unsupported is not None)
        if populated_count != 1:
            raise ValueError("Exactly one of scenario or unsupported must be populated.")

        if self.supported and self.scenario is None:
            raise ValueError("Supported generation results must include a scenario.")

        if not self.supported and self.unsupported is None:
            raise ValueError("Unsupported generation results must include details.")


class ScenarioGenerator(Protocol):
    """Provider-agnostic requirement-to-scenario generator interface."""

    def generate(self, requirement_id: str, requirement_text: str) -> GenerationResult:
        """Generate a structured scenario proposal or unsupported explanation."""


MODEL_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["status", "scenario", "unsupported"],
    "properties": {
        "status": {"type": "string", "enum": ["SUPPORTED", "UNSUPPORTED"]},
        "scenario": {
            "anyOf": [
                {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["requirement", "mission", "trigger", "fault", "acceptance"],
                    "properties": {
                        "requirement": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["id", "text"],
                            "properties": {
                                "id": {"type": "string"},
                                "text": {"type": "string"},
                            },
                        },
                        "mission": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["path"],
                            "properties": {
                                "path": {
                                    "type": "string",
                                    "enum": [TRUSTED_MISSION_PATH],
                                },
                            },
                        },
                        "trigger": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["mission_sequence"],
                            "properties": {
                                "mission_sequence": {
                                    "type": "integer",
                                    "minimum": 0,
                                },
                            },
                        },
                        "fault": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["type", "duration_seconds", "injected_fix_type"],
                            "properties": {
                                "type": {"type": "string", "enum": ["gps_fix_loss"]},
                                "duration_seconds": {
                                    "type": "number",
                                    "exclusiveMinimum": 0,
                                },
                                "injected_fix_type": {
                                    "type": "integer",
                                    "minimum": 0,
                                },
                            },
                        },
                        "acceptance": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": [
                                "gps_loss_fix_type_below",
                                "gps_recovery_fix_type_at_least",
                                "gps_recovery_satellites_greater_than",
                                "require_remained_armed",
                                "require_mission_progress_after_recovery",
                                "require_eventual_disarm",
                            ],
                            "properties": {
                                "gps_loss_fix_type_below": {
                                    "type": "integer",
                                    "exclusiveMinimum": 0,
                                },
                                "gps_recovery_fix_type_at_least": {
                                    "type": "integer",
                                    "minimum": 0,
                                },
                                "gps_recovery_satellites_greater_than": {
                                    "type": "integer",
                                    "minimum": 0,
                                },
                                "require_remained_armed": {"type": "boolean"},
                                "require_mission_progress_after_recovery": {"type": "boolean"},
                                "require_eventual_disarm": {"type": "boolean"},
                            },
                        },
                    },
                },
                {"type": "null"},
            ]
        },
        "unsupported": {
            "anyOf": [
                {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["reason", "required_capability"],
                    "properties": {
                        "reason": {"type": "string"},
                        "required_capability": {"type": "string"},
                    },
                },
                {"type": "null"},
            ]
        },
    },
}


SYSTEM_INSTRUCTIONS = f"""You propose flight-test verification scenarios only.
You do not execute anything, command a vehicle, run a simulator, or determine PASS/FAIL.

The engine currently supports only this trusted vocabulary:
- fault.type: gps_fix_loss
- mission.path: {TRUSTED_MISSION_PATH}
- GPS fault fields: duration_seconds, injected_fix_type
- trigger field: mission_sequence
- deterministic acceptance fields:
  gps_loss_fix_type_below
  gps_recovery_fix_type_at_least
  gps_recovery_satellites_greater_than
  require_remained_armed
  require_mission_progress_after_recovery
  require_eventual_disarm

Do not invent fault types, MAVLink commands, simulator parameters, shell commands,
Python code, missions, acceptance checks, or execution logic.

If the requirement cannot be represented with this exact vocabulary, return
UNSUPPORTED with a clear reason and required capability.

For supported GPS-loss requirements, use numeric values explicitly stated by the
requirement, especially duration_seconds. Do not silently invent safety-critical
numerical acceptance values from ambiguous language.

You may use these trusted engine defaults when the requirement implies a GPS
loss/recovery scenario but omits primitive implementation details:
- mission.path = {TRUSTED_MISSION_PATH}
- trigger.mission_sequence = {DEFAULT_TRIGGER_SEQUENCE}
- fault.injected_fix_type = {DEFAULT_INJECTED_FIX_TYPE}
- acceptance.gps_loss_fix_type_below = {DEFAULT_GPS_LOSS_FIX_TYPE_BELOW}
- acceptance.gps_recovery_fix_type_at_least = {DEFAULT_GPS_RECOVERY_FIX_TYPE_AT_LEAST}
- acceptance.gps_recovery_satellites_greater_than = {DEFAULT_GPS_RECOVERY_SATELLITES_GREATER_THAN}
- acceptance.require_remained_armed = true
- acceptance.require_mission_progress_after_recovery = true
- acceptance.require_eventual_disarm = true

The requirement id and text are supplied by the caller and must be preserved.
"""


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

    raise ModelOutputValidationError("Provider response did not contain JSON text.")


def _loads_model_json(response_text: str) -> Mapping[str, Any]:
    """Parse a model JSON response as a mapping."""
    try:
        loaded = json.loads(response_text)
    except json.JSONDecodeError as exc:
        raise ModelOutputValidationError(f"Provider response was not valid JSON: {exc}") from exc

    if not isinstance(loaded, Mapping):
        raise ModelOutputValidationError("Provider response must be a JSON object.")

    return loaded


def _require_non_empty_string(value: Any, field_name: str) -> str:
    """Validate a non-empty string from untrusted model data."""
    if not isinstance(value, str) or not value.strip():
        raise ModelOutputValidationError(f"{field_name} must be a non-empty string.")

    return value.strip()


def _scenario_mapping_with_caller_requirement(
    requirement_id: str,
    requirement_text: str,
    scenario_data: Any,
) -> Mapping[str, Any]:
    """Preserve caller-supplied requirement fields before local scenario validation."""
    if not isinstance(scenario_data, Mapping):
        raise ModelOutputValidationError("SUPPORTED model output must include a scenario object.")

    scenario_mapping = dict(scenario_data)
    requirement_mapping = scenario_mapping.get("requirement", {})
    if requirement_mapping is None:
        requirement_mapping = {}

    if not isinstance(requirement_mapping, Mapping):
        raise ModelOutputValidationError("scenario.requirement must be an object.")

    requirement_mapping = dict(requirement_mapping)
    requirement_mapping["id"] = requirement_id
    requirement_mapping["text"] = requirement_text
    scenario_mapping["requirement"] = requirement_mapping
    return scenario_mapping


def build_generation_result_from_model_data(
    requirement_id: str,
    requirement_text: str,
    model_data: Mapping[str, Any],
) -> GenerationResult:
    """Validate untrusted provider data and convert it to a GenerationResult."""
    if not isinstance(model_data, Mapping):
        raise ModelOutputValidationError("Model output must be a mapping.")

    status = model_data.get("status")
    scenario_data = model_data.get("scenario")
    unsupported_data = model_data.get("unsupported")

    if status == "SUPPORTED":
        if unsupported_data is not None:
            raise ModelOutputValidationError("SUPPORTED output must not include unsupported data.")

        scenario_mapping = _scenario_mapping_with_caller_requirement(
            requirement_id,
            requirement_text,
            scenario_data,
        )
        return GenerationResult(
            supported=True,
            scenario=validate_scenario_data(scenario_mapping),
        )

    if status == "UNSUPPORTED":
        if scenario_data is not None:
            raise ModelOutputValidationError("UNSUPPORTED output must not include a scenario.")

        if not isinstance(unsupported_data, Mapping):
            raise ModelOutputValidationError(
                "UNSUPPORTED output must include unsupported details."
            )

        unsupported = UnsupportedRequirement(
            reason=_require_non_empty_string(unsupported_data.get("reason"), "reason"),
            required_capability=_require_non_empty_string(
                unsupported_data.get("required_capability"),
                "required_capability",
            ),
        )
        return GenerationResult(supported=False, unsupported=unsupported)

    raise ModelOutputValidationError("Model output status must be SUPPORTED or UNSUPPORTED.")


def _scenario_to_yaml_mapping(scenario: ScenarioDefinition) -> dict[str, Any]:
    """Convert a validated scenario definition to plain YAML-safe data."""
    return {
        "requirement": {
            "id": scenario.requirement_id,
            "text": scenario.requirement_text,
        },
        "mission": {
            "path": scenario.mission.path,
        },
        "trigger": {
            "mission_sequence": scenario.trigger.mission_sequence,
        },
        "fault": {
            "type": scenario.fault.type,
            "duration_seconds": scenario.fault.duration_seconds,
            "injected_fix_type": scenario.fault.injected_fix_type,
        },
        "acceptance": {
            "gps_loss_fix_type_below": scenario.acceptance.gps_loss_fix_type_below,
            "gps_recovery_fix_type_at_least": (
                scenario.acceptance.gps_recovery_fix_type_at_least
            ),
            "gps_recovery_satellites_greater_than": (
                scenario.acceptance.gps_recovery_satellites_greater_than
            ),
            "require_remained_armed": scenario.acceptance.require_remained_armed,
            "require_mission_progress_after_recovery": (
                scenario.acceptance.require_mission_progress_after_recovery
            ),
            "require_eventual_disarm": scenario.acceptance.require_eventual_disarm,
        },
    }


def write_proposed_scenario(
    scenario: ScenarioDefinition,
    output_path: str | Path,
    *,
    overwrite: bool = False,
) -> None:
    """Write a validated scenario proposal as YAML for human review."""
    if yaml is None:
        raise GenerationProviderError("PyYAML is required to write scenario proposals.")

    path = Path(output_path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing proposal: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            _scenario_to_yaml_mapping(scenario),
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )


class OpenAIScenarioGenerator:
    """OpenAI-backed implementation of the ScenarioGenerator interface."""

    def __init__(
        self,
        *,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        client_factory: Optional[Any] = None,
    ) -> None:
        self.model = model or os.environ.get("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise GenerationProviderError("OPENAI_API_KEY is required.")

        if client_factory is None:
            try:
                from openai import OpenAI
            except ModuleNotFoundError as exc:
                raise GenerationProviderError(
                    "The openai package is required for OpenAI generation."
                ) from exc

            client_factory = OpenAI

        self._client = client_factory(api_key=self.api_key)

    def generate(self, requirement_id: str, requirement_text: str) -> GenerationResult:
        """Generate a scenario proposal using OpenAI structured output."""
        user_input = (
            f"Requirement ID: {requirement_id}\n\n"
            f"Requirement text:\n{requirement_text}"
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
                        "name": "scenario_generation_result",
                        "schema": MODEL_RESPONSE_SCHEMA,
                        "strict": True,
                    }
                },
            )
        except Exception as exc:  # pragma: no cover - exercised with fake client in tests.
            raise GenerationProviderError(f"OpenAI scenario generation failed: {exc}") from exc

        model_data = _loads_model_json(_extract_response_text(response))
        return build_generation_result_from_model_data(
            requirement_id,
            requirement_text,
            model_data,
        )


def _build_parser() -> argparse.ArgumentParser:
    """Build the requirement generation CLI parser."""
    parser = argparse.ArgumentParser(
        description="Generate a validated advisory scenario proposal from a requirement."
    )
    parser.add_argument("--requirement-id", required=True)
    parser.add_argument("--requirement-text", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _print_supported_summary(
    requirement_id: str,
    scenario: ScenarioDefinition,
    output_path: str | Path,
) -> None:
    """Print a human-review-oriented supported proposal summary."""
    print(f"Requirement: {requirement_id}")
    print("Status: SUPPORTED")
    print()
    print("Proposed verification scenario:")
    print(f"  Mission: {scenario.mission.path}")
    print(f"  Fault: {scenario.fault.type}")
    print(f"  Trigger sequence: {scenario.trigger.mission_sequence}")
    print(f"  Duration: {scenario.fault.duration_seconds} s")
    print()
    print("Deterministic acceptance criteria:")
    print(f"  GPS loss fix type below: {scenario.acceptance.gps_loss_fix_type_below}")
    print(
        "  GPS recovery fix type at least: "
        f"{scenario.acceptance.gps_recovery_fix_type_at_least}"
    )
    print(
        "  GPS recovery satellites greater than: "
        f"{scenario.acceptance.gps_recovery_satellites_greater_than}"
    )
    print(f"  Require remained armed: {scenario.acceptance.require_remained_armed}")
    print(
        "  Require mission progress after recovery: "
        f"{scenario.acceptance.require_mission_progress_after_recovery}"
    )
    print(f"  Require eventual disarm: {scenario.acceptance.require_eventual_disarm}")
    print()
    print("Proposal saved:")
    print(f"  {output_path}")
    print()
    print("NOT EXECUTED")
    print("Human review is required before scenario execution.")


def _print_unsupported_summary(
    requirement_id: str,
    unsupported: UnsupportedRequirement,
) -> None:
    """Print an unsupported requirement summary."""
    print(f"Requirement: {requirement_id}")
    print("Status: UNSUPPORTED")
    print(f"Reason: {unsupported.reason}")
    print(f"Required capability: {unsupported.required_capability}")


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    generator: Optional[ScenarioGenerator] = None,
) -> int:
    """Run the advisory scenario proposal CLI without executing the scenario."""
    args = _build_parser().parse_args(argv)

    try:
        active_generator = generator or OpenAIScenarioGenerator(model=args.model)
        result = active_generator.generate(args.requirement_id, args.requirement_text)

        if not result.supported:
            assert result.unsupported is not None
            _print_unsupported_summary(args.requirement_id, result.unsupported)
            return EXIT_UNSUPPORTED

        assert result.scenario is not None
        write_proposed_scenario(result.scenario, args.output, overwrite=args.overwrite)
        _print_supported_summary(args.requirement_id, result.scenario, args.output)
        return EXIT_PROPOSAL_GENERATED

    except (ScenarioValidationError, ModelOutputValidationError, FileExistsError) as exc:
        print(f"Invalid model output / validation failure: {exc}")
        return EXIT_INVALID_MODEL_OUTPUT
    except GenerationProviderError as exc:
        print(f"Provider/API failure: {exc}")
        return EXIT_PROVIDER_FAILURE


if __name__ == "__main__":
    raise SystemExit(main())
