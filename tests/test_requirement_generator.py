"""Unit tests for advisory requirement-to-scenario proposal generation."""

from __future__ import annotations

import contextlib
import importlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


requirement_generator = importlib.import_module("src.requirement_generator")
scenario_module = importlib.import_module("src.scenario")
mission_runner = importlib.import_module("src.mission_runner")


def supported_model_data(**overrides):
    """Create a model-shaped supported scenario response."""
    data = {
        "status": "SUPPORTED",
        "scenario": {
            "requirement": {
                "id": "MODEL-SHOULD-NOT-WIN",
                "text": "model text should not win",
            },
            "mission": {"path": "scenarios/basic_auto_mission.waypoints"},
            "trigger": {"mission_sequence": 2},
            "fault": {
                "type": "gps_fix_loss",
                "duration_seconds": 5.0,
                "injected_fix_type": 1,
            },
            "acceptance": {
                "gps_loss_fix_type_below": 3,
                "gps_recovery_fix_type_at_least": 3,
                "gps_recovery_satellites_greater_than": 0,
                "require_remained_armed": True,
                "require_mission_progress_after_recovery": True,
                "require_eventual_disarm": True,
            },
        },
        "unsupported": None,
    }
    data.update(overrides)
    return data


def unsupported_model_data():
    """Create a model-shaped unsupported response."""
    return {
        "status": "UNSUPPORTED",
        "scenario": None,
        "unsupported": {
            "reason": "No trusted wind-disturbance primitive exists.",
            "required_capability": "wind disturbance simulation",
        },
    }


def generation_result_from_data(data, requirement_id="REQ-NAV-002", requirement_text="text"):
    """Build a GenerationResult from fake model data."""
    return requirement_generator.build_generation_result_from_model_data(
        requirement_id,
        requirement_text,
        data,
    )


class FakeGenerator:
    """Fake ScenarioGenerator for CLI tests."""

    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def generate(self, requirement_id, requirement_text):
        self.calls.append((requirement_id, requirement_text))
        if self.error is not None:
            raise self.error
        return self.result


class RequirementGeneratorTests(unittest.TestCase):
    def test_supported_gps_loss_requirement_creates_valid_scenario_definition(self):
        result = generation_result_from_data(
            supported_model_data(),
            requirement_text=(
                "During an autonomous mission, a 5-second GPS loss shall not cause "
                "loss of the vehicle and the mission shall resume."
            ),
        )

        self.assertTrue(result.supported)
        self.assertEqual(result.scenario.fault.type, "gps_fix_loss")
        self.assertEqual(result.scenario.fault.duration_seconds, 5.0)

    def test_generated_supported_data_goes_through_existing_scenario_validation(self):
        scenario = generation_result_from_data(supported_model_data()).scenario

        self.assertIsInstance(scenario, scenario_module.ScenarioDefinition)
        self.assertEqual(scenario.mission.path, "scenarios/basic_auto_mission.waypoints")

    def test_unsupported_fault_type_from_model_is_rejected(self):
        data = supported_model_data()
        data["scenario"]["fault"]["type"] = "motor_failure"

        with self.assertRaisesRegex(scenario_module.ScenarioValidationError, "Unsupported"):
            generation_result_from_data(data)

    def test_malformed_generated_structure_is_rejected(self):
        data = supported_model_data(scenario="not a mapping")

        with self.assertRaisesRegex(
            requirement_generator.ModelOutputValidationError,
            "scenario object",
        ):
            generation_result_from_data(data)

    def test_missing_safety_critical_field_is_rejected(self):
        data = supported_model_data()
        del data["scenario"]["acceptance"]["require_eventual_disarm"]

        with self.assertRaisesRegex(
            scenario_module.ScenarioValidationError,
            "require_eventual_disarm",
        ):
            generation_result_from_data(data)

    def test_unsupported_requirement_produces_unsupported_requirement(self):
        result = generation_result_from_data(unsupported_model_data())

        self.assertFalse(result.supported)
        self.assertEqual(
            result.unsupported.required_capability,
            "wind disturbance simulation",
        )

    def test_unsupported_requirement_does_not_write_yaml(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "wind.proposed.yaml"
            generator = FakeGenerator(generation_result_from_data(unsupported_model_data()))

            exit_code = requirement_generator.main(
                [
                    "--requirement-id",
                    "REQ-WIND-001",
                    "--requirement-text",
                    "The aircraft shall tolerate a 10-knot crosswind.",
                    "--output",
                    str(output_path),
                ],
                generator=generator,
            )

            self.assertEqual(exit_code, requirement_generator.EXIT_UNSUPPORTED)
            self.assertFalse(output_path.exists())

    def test_valid_proposal_writes_yaml_readable_by_load_scenario(self):
        result = generation_result_from_data(supported_model_data())

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "req_nav_002.proposed.yaml"

            requirement_generator.write_proposed_scenario(result.scenario, output_path)
            loaded = scenario_module.load_scenario(output_path)

        self.assertEqual(loaded.requirement_id, "REQ-NAV-002")
        self.assertEqual(loaded.fault.duration_seconds, 5.0)

    def test_proposal_filename_is_not_overwritten_by_default(self):
        result = generation_result_from_data(supported_model_data())

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "req_nav_002.proposed.yaml"
            output_path.write_text("reviewed artifact", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                requirement_generator.write_proposed_scenario(result.scenario, output_path)

            self.assertEqual(output_path.read_text(encoding="utf-8"), "reviewed artifact")

    def test_overwrite_permits_explicit_replacement(self):
        result = generation_result_from_data(supported_model_data())

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "req_nav_002.proposed.yaml"
            output_path.write_text("old", encoding="utf-8")

            requirement_generator.write_proposed_scenario(
                result.scenario,
                output_path,
                overwrite=True,
            )

            self.assertIn("REQ-NAV-002", output_path.read_text(encoding="utf-8"))

    def test_proposal_generation_sends_no_mavlink_commands(self):
        original_open_connection = mission_runner.open_mavlink_connection

        def fail_if_called(*args, **kwargs):
            raise AssertionError("proposal generation must not open MAVLink")

        try:
            mission_runner.open_mavlink_connection = fail_if_called
            result = generation_result_from_data(supported_model_data())
        finally:
            mission_runner.open_mavlink_connection = original_open_connection

        self.assertTrue(result.supported)

    def test_proposal_generation_never_calls_mission_runner_execution(self):
        original_execute = mission_runner.execute_auto_mission_with_gps_outage

        def fail_if_called(*args, **kwargs):
            raise AssertionError("proposal generation must not execute a mission")

        try:
            mission_runner.execute_auto_mission_with_gps_outage = fail_if_called
            result = generation_result_from_data(supported_model_data())
        finally:
            mission_runner.execute_auto_mission_with_gps_outage = original_execute

        self.assertTrue(result.supported)

    def test_supported_proposal_cli_returns_exit_code_zero(self):
        result = generation_result_from_data(supported_model_data())

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "req_nav_002.proposed.yaml"
            generator = FakeGenerator(result)

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                exit_code = requirement_generator.main(
                    [
                        "--requirement-id",
                        "REQ-NAV-002",
                        "--requirement-text",
                        "During an autonomous mission, a 5-second GPS loss shall recover.",
                        "--output",
                        str(output_path),
                    ],
                    generator=generator,
                )

        self.assertEqual(exit_code, requirement_generator.EXIT_PROPOSAL_GENERATED)
        self.assertIn("Status: SUPPORTED", stdout.getvalue())
        self.assertIn("NOT EXECUTED", stdout.getvalue())

    def test_unsupported_requirement_returns_exit_code_two(self):
        generator = FakeGenerator(generation_result_from_data(unsupported_model_data()))

        stdout = io.StringIO()
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "wind.proposed.yaml"
            with contextlib.redirect_stdout(stdout):
                exit_code = requirement_generator.main(
                    [
                        "--requirement-id",
                        "REQ-WIND-001",
                        "--requirement-text",
                        "The aircraft shall tolerate a 10-knot crosswind.",
                        "--output",
                        str(output_path),
                    ],
                    generator=generator,
                )

        self.assertEqual(exit_code, requirement_generator.EXIT_UNSUPPORTED)
        self.assertIn("Status: UNSUPPORTED", stdout.getvalue())

    def test_invalid_model_response_validation_returns_exit_code_three(self):
        generator = FakeGenerator(
            error=requirement_generator.ModelOutputValidationError("bad model output")
        )

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            exit_code = requirement_generator.main(
                [
                    "--requirement-id",
                    "REQ-BAD-001",
                    "--requirement-text",
                    "bad",
                    "--output",
                    "unused.proposed.yaml",
                ],
                generator=generator,
            )

        self.assertEqual(exit_code, requirement_generator.EXIT_INVALID_MODEL_OUTPUT)
        self.assertIn("validation failure", stdout.getvalue())

    def test_provider_failure_returns_exit_code_four(self):
        generator = FakeGenerator(
            error=requirement_generator.GenerationProviderError("provider unavailable")
        )

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            exit_code = requirement_generator.main(
                [
                    "--requirement-id",
                    "REQ-NAV-002",
                    "--requirement-text",
                    "text",
                    "--output",
                    "unused.proposed.yaml",
                ],
                generator=generator,
            )

        self.assertEqual(exit_code, requirement_generator.EXIT_PROVIDER_FAILURE)
        self.assertIn("Provider/API failure", stdout.getvalue())

    def test_openai_api_key_is_read_from_environment_never_embedded(self):
        calls = []

        def fake_client_factory(api_key):
            calls.append(api_key)
            return SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: None))

        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "test-env-key"}, clear=True):
            requirement_generator.OpenAIScenarioGenerator(
                client_factory=fake_client_factory,
            )

        self.assertEqual(calls, ["test-env-key"])
        self.assertNotEqual(calls[0], "")

    def test_model_selection_can_be_configured_without_scenario_execution_code(self):
        created_requests = []

        class FakeResponses:
            def create(self, **kwargs):
                created_requests.append(kwargs)
                return SimpleNamespace(output_text='{"status":"UNSUPPORTED","scenario":null,"unsupported":{"reason":"x","required_capability":"y"}}')

        def fake_client_factory(api_key):
            return SimpleNamespace(responses=FakeResponses())

        generator = requirement_generator.OpenAIScenarioGenerator(
            model="custom-model",
            api_key="key",
            client_factory=fake_client_factory,
        )
        generator.generate("REQ-X", "unsupported")

        self.assertEqual(created_requests[0]["model"], "custom-model")

    def test_requirement_id_supplied_by_user_is_preserved(self):
        result = generation_result_from_data(
            supported_model_data(),
            requirement_id="REQ-CALLER-123",
        )

        self.assertEqual(result.scenario.requirement_id, "REQ-CALLER-123")

    def test_requirement_text_supplied_by_user_is_preserved(self):
        result = generation_result_from_data(
            supported_model_data(),
            requirement_text="caller requirement text",
        )

        self.assertEqual(result.scenario.requirement_text, "caller requirement text")

    def test_generated_yaml_contains_only_approved_scenario_fields(self):
        result = generation_result_from_data(supported_model_data())

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "req_nav_002.proposed.yaml"
            requirement_generator.write_proposed_scenario(result.scenario, output_path)
            loaded_yaml = output_path.read_text(encoding="utf-8")

        self.assertIn("requirement:", loaded_yaml)
        self.assertIn("mission:", loaded_yaml)
        self.assertIn("trigger:", loaded_yaml)
        self.assertIn("fault:", loaded_yaml)
        self.assertIn("acceptance:", loaded_yaml)
        self.assertNotIn("!!python", loaded_yaml)
        self.assertNotIn("python_code", loaded_yaml)
        self.assertNotIn("shell_command", loaded_yaml)
        self.assertNotIn("mavlink_command", loaded_yaml)

    def test_arbitrary_executable_model_content_cannot_cross_validation_boundary(self):
        data = supported_model_data()
        data["scenario"]["python_code"] = "import os; os.system('rm -rf /')"
        data["scenario"]["shell_command"] = "rm -rf /"
        data["scenario"]["mavlink_command"] = "COMMAND_LONG"

        with self.assertRaisesRegex(scenario_module.ScenarioValidationError, "Unsupported"):
            generation_result_from_data(data)


if __name__ == "__main__":
    unittest.main()
