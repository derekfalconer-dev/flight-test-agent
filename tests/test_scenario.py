"""Unit tests for structured scenario loading and trusted execution."""

from __future__ import annotations

import contextlib
import importlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


scenario_module = importlib.import_module("src.scenario")
mission_runner = importlib.import_module("src.mission_runner")


VALID_SCENARIO = """requirement:
  id: REQ-NAV-001
  text: >
    During an autonomous mission, a 5-second GPS loss must not cause
    vehicle loss and the mission must resume after GPS restoration.

mission:
  path: scenarios/basic_auto_mission.waypoints

trigger:
  mission_sequence: 2

fault:
  type: gps_fix_loss
  duration_seconds: 5.0
  injected_fix_type: 1

acceptance:
  gps_loss_fix_type_below: 3
  gps_recovery_fix_type_at_least: 3
  gps_recovery_satellites_greater_than: 0
  require_remained_armed: true
  require_mission_progress_after_recovery: true
  require_eventual_disarm: true
"""


def write_temp_scenario(contents):
    """Write scenario YAML to a temporary file."""
    temporary_directory = tempfile.TemporaryDirectory()
    path = Path(temporary_directory.name) / "scenario.yaml"
    path.write_text(contents, encoding="utf-8")
    return temporary_directory, path


def load_temp_scenario(contents=VALID_SCENARIO):
    """Load a temporary scenario and register cleanup with the caller."""
    temporary_directory, path = write_temp_scenario(contents)
    return temporary_directory, path, scenario_module.load_scenario(path)


def make_outage_result(**overrides):
    """Create a deterministic synthetic GPS outage result."""
    values = {
        "requested_duration_seconds": 5.0,
        "original_fix_type_parameter": 6.0,
        "injected_fix_type_parameter": 1.0,
        "restored_fix_type_parameter": 6.0,
        "observed_loss_fix_type": 1,
        "observed_loss_satellites": 0,
        "recovered_fix_type": 6,
        "recovered_satellites": 10,
        "gps_restored": True,
        "actual_outage_duration_seconds": 5.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def make_result(**overrides):
    """Create a deterministic synthetic AUTO mission GPS outage result."""
    values = {
        "mission_item_count": 6,
        "outage_result": make_outage_result(),
        "outage_trigger_sequence": 2,
        "mode_after_recovery": "AUTO",
        "remained_armed_during_outage": True,
        "mission_progress_after_recovery": (3, 4, 5),
        "final_sequence_observed": 5,
        "eventually_disarmed": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class ScenarioLoadingTests(unittest.TestCase):
    def test_valid_req_nav_001_yaml_loads_correctly(self):
        scenario = scenario_module.load_scenario("scenarios/req_nav_001.yaml")

        self.assertEqual(scenario.requirement_id, "REQ-NAV-001")

    def test_requirement_id_is_preserved(self):
        temporary_directory, path, scenario = load_temp_scenario()
        self.addCleanup(temporary_directory.cleanup)

        self.assertEqual(scenario.requirement_id, "REQ-NAV-001")

    def test_mission_path_is_preserved(self):
        temporary_directory, path, scenario = load_temp_scenario()
        self.addCleanup(temporary_directory.cleanup)

        self.assertEqual(scenario.mission.path, "scenarios/basic_auto_mission.waypoints")

    def test_trigger_sequence_is_parsed(self):
        temporary_directory, path, scenario = load_temp_scenario()
        self.addCleanup(temporary_directory.cleanup)

        self.assertEqual(scenario.trigger.mission_sequence, 2)

    def test_gps_duration_is_parsed(self):
        temporary_directory, path, scenario = load_temp_scenario()
        self.addCleanup(temporary_directory.cleanup)

        self.assertEqual(scenario.fault.duration_seconds, 5.0)

    def test_injected_fix_type_is_parsed(self):
        temporary_directory, path, scenario = load_temp_scenario()
        self.addCleanup(temporary_directory.cleanup)

        self.assertEqual(scenario.fault.injected_fix_type, 1)

    def test_acceptance_thresholds_are_parsed(self):
        temporary_directory, path, scenario = load_temp_scenario()
        self.addCleanup(temporary_directory.cleanup)

        self.assertEqual(scenario.acceptance.gps_loss_fix_type_below, 3)
        self.assertEqual(scenario.acceptance.gps_recovery_fix_type_at_least, 3)
        self.assertEqual(
            scenario.acceptance.gps_recovery_satellites_greater_than,
            0,
        )
        self.assertTrue(scenario.acceptance.require_remained_armed)
        self.assertTrue(scenario.acceptance.require_mission_progress_after_recovery)
        self.assertTrue(scenario.acceptance.require_eventual_disarm)

    def test_missing_requirement_section_fails(self):
        contents = VALID_SCENARIO.replace("requirement:\n", "missing_requirement:\n", 1)
        temporary_directory, path = write_temp_scenario(contents)
        self.addCleanup(temporary_directory.cleanup)

        with self.assertRaisesRegex(
            scenario_module.ScenarioValidationError,
            "requirement",
        ):
            scenario_module.load_scenario(path)

    def test_missing_mission_path_fails(self):
        contents = VALID_SCENARIO.replace(
            "  path: scenarios/basic_auto_mission.waypoints\n",
            "",
        )
        temporary_directory, path = write_temp_scenario(contents)
        self.addCleanup(temporary_directory.cleanup)

        with self.assertRaisesRegex(scenario_module.ScenarioValidationError, "mission.path"):
            scenario_module.load_scenario(path)

    def test_missing_fault_section_fails(self):
        contents = VALID_SCENARIO.replace("fault:\n", "missing_fault:\n", 1)
        temporary_directory, path = write_temp_scenario(contents)
        self.addCleanup(temporary_directory.cleanup)

        with self.assertRaisesRegex(scenario_module.ScenarioValidationError, "fault"):
            scenario_module.load_scenario(path)

    def test_unsupported_fault_type_fails(self):
        contents = VALID_SCENARIO.replace("type: gps_fix_loss", "type: motor_failure")
        temporary_directory, path = write_temp_scenario(contents)
        self.addCleanup(temporary_directory.cleanup)

        with self.assertRaisesRegex(
            scenario_module.ScenarioValidationError,
            "Unsupported fault type",
        ):
            scenario_module.load_scenario(path)

    def test_zero_duration_fails(self):
        contents = VALID_SCENARIO.replace("duration_seconds: 5.0", "duration_seconds: 0")
        temporary_directory, path = write_temp_scenario(contents)
        self.addCleanup(temporary_directory.cleanup)

        with self.assertRaisesRegex(
            scenario_module.ScenarioValidationError,
            "duration_seconds",
        ):
            scenario_module.load_scenario(path)

    def test_negative_duration_fails(self):
        contents = VALID_SCENARIO.replace("duration_seconds: 5.0", "duration_seconds: -1")
        temporary_directory, path = write_temp_scenario(contents)
        self.addCleanup(temporary_directory.cleanup)

        with self.assertRaisesRegex(
            scenario_module.ScenarioValidationError,
            "duration_seconds",
        ):
            scenario_module.load_scenario(path)

    def test_negative_trigger_sequence_fails(self):
        contents = VALID_SCENARIO.replace("mission_sequence: 2", "mission_sequence: -1")
        temporary_directory, path = write_temp_scenario(contents)
        self.addCleanup(temporary_directory.cleanup)

        with self.assertRaisesRegex(
            scenario_module.ScenarioValidationError,
            "mission_sequence",
        ):
            scenario_module.load_scenario(path)

    def test_repeated_gps_loss_yaml_loads_correctly(self):
        scenario = scenario_module.load_scenario(
            "scenarios/req_nav_001_repeated_gps_loss.yaml"
        )

        self.assertEqual("repeated_gps_loss", scenario.fault.type)
        self.assertEqual(3, scenario.fault.count)
        self.assertEqual(30.0, scenario.fault.recovery_interval_seconds)

    def test_degraded_gps_recovery_yaml_loads_correctly(self):
        scenario = scenario_module.load_scenario(
            "scenarios/req_nav_001_degraded_gps_recovery.yaml"
        )

        self.assertEqual("degraded_gps_recovery", scenario.fault.type)
        self.assertEqual(2, scenario.fault.degraded_fix_type)
        self.assertEqual(5.0, scenario.fault.degraded_duration_seconds)

    def test_missing_repeated_count_fails(self):
        contents = VALID_SCENARIO.replace(
            "fault:\n  type: gps_fix_loss\n  duration_seconds: 5.0\n  injected_fix_type: 1\n",
            "fault:\n  type: repeated_gps_loss\n  duration_seconds: 5.0\n  recovery_interval_seconds: 30.0\n",
        )
        temporary_directory, path = write_temp_scenario(contents)
        self.addCleanup(temporary_directory.cleanup)

        with self.assertRaisesRegex(scenario_module.ScenarioValidationError, "count"):
            scenario_module.load_scenario(path)

    def test_missing_repeated_recovery_interval_fails(self):
        contents = VALID_SCENARIO.replace(
            "fault:\n  type: gps_fix_loss\n  duration_seconds: 5.0\n  injected_fix_type: 1\n",
            "fault:\n  type: repeated_gps_loss\n  duration_seconds: 5.0\n  count: 3\n",
        )
        temporary_directory, path = write_temp_scenario(contents)
        self.addCleanup(temporary_directory.cleanup)

        with self.assertRaisesRegex(
            scenario_module.ScenarioValidationError,
            "recovery_interval_seconds",
        ):
            scenario_module.load_scenario(path)

    def test_missing_degraded_duration_fails(self):
        contents = VALID_SCENARIO.replace(
            "fault:\n  type: gps_fix_loss\n  duration_seconds: 5.0\n  injected_fix_type: 1\n",
            "fault:\n  type: degraded_gps_recovery\n  duration_seconds: 5.0\n  degraded_fix_type: 2\n",
        )
        temporary_directory, path = write_temp_scenario(contents)
        self.addCleanup(temporary_directory.cleanup)

        with self.assertRaisesRegex(
            scenario_module.ScenarioValidationError,
            "degraded_duration_seconds",
        ):
            scenario_module.load_scenario(path)

    def test_missing_acceptance_criterion_fails(self):
        contents = VALID_SCENARIO.replace(
            "  require_eventual_disarm: true\n",
            "",
        )
        temporary_directory, path = write_temp_scenario(contents)
        self.addCleanup(temporary_directory.cleanup)

        with self.assertRaisesRegex(
            scenario_module.ScenarioValidationError,
            "require_eventual_disarm",
        ):
            scenario_module.load_scenario(path)

    def test_scenario_loading_itself_sends_no_mavlink_commands(self):
        original_open_connection = mission_runner.open_mavlink_connection

        def fail_if_called(*args, **kwargs):
            raise AssertionError("loading a scenario must not open MAVLink")

        try:
            mission_runner.open_mavlink_connection = fail_if_called
            scenario = scenario_module.load_scenario("scenarios/req_nav_001.yaml")
        finally:
            mission_runner.open_mavlink_connection = original_open_connection

        self.assertEqual(scenario.requirement_id, "REQ-NAV-001")


class ScenarioExecutionTests(unittest.TestCase):
    def test_scenario_without_execute_scenario_sends_no_commands(self):
        original_open_connection = mission_runner.open_mavlink_connection

        def fail_if_called(*args, **kwargs):
            raise AssertionError("open_mavlink_connection should not be called")

        try:
            mission_runner.open_mavlink_connection = fail_if_called
            exit_code = mission_runner.main(["--scenario", "scenarios/req_nav_001.yaml"])
        finally:
            mission_runner.open_mavlink_connection = original_open_connection

        self.assertEqual(exit_code, 0)

    def test_execute_scenario_composes_existing_mission_fault_functions(self):
        scenario = scenario_module.load_scenario("scenarios/req_nav_001.yaml")
        original_execute = mission_runner.execute_auto_mission_with_gps_outage
        calls = []

        def fake_execute_auto_mission_with_gps_outage(
            connection,
            mission_path,
            outage_duration_seconds=5.0,
            takeoff_staging_altitude_m=3.0,
            timeout_seconds=30.0,
            *,
            outage_trigger_sequence=2,
            trigger_definition=None,
            fault_definition=None,
            injected_fix_type=1.0,
            progress_callback=None,
        ):
            calls.append(
                {
                    "connection": connection,
                    "mission_path": mission_path,
                    "outage_duration_seconds": outage_duration_seconds,
                    "takeoff_staging_altitude_m": takeoff_staging_altitude_m,
                    "timeout_seconds": timeout_seconds,
                    "outage_trigger_sequence": outage_trigger_sequence,
                    "fault_definition": fault_definition,
                    "injected_fix_type": injected_fix_type,
                }
            )
            return make_result()

        try:
            mission_runner.execute_auto_mission_with_gps_outage = (
                fake_execute_auto_mission_with_gps_outage
            )
            result = scenario_module.execute_scenario(
                "connection",
                scenario,
                takeoff_staging_altitude_m=4.0,
                timeout_seconds=6.0,
            )
        finally:
            mission_runner.execute_auto_mission_with_gps_outage = original_execute

        self.assertTrue(result.eventually_disarmed)
        self.assertEqual(
            calls,
            [
                {
                    "connection": "connection",
                    "mission_path": "scenarios/basic_auto_mission.waypoints",
                    "outage_duration_seconds": 5.0,
                    "takeoff_staging_altitude_m": 4.0,
                    "timeout_seconds": 6.0,
                    "outage_trigger_sequence": 2,
                    "fault_definition": scenario.fault,
                    "injected_fix_type": 1,
                }
            ],
        )

    def test_scenario_pass_returns_exit_code_zero(self):
        original_open_connection = mission_runner.open_mavlink_connection
        original_execute_scenario = mission_runner.execute_scenario

        def fake_open_connection(connection_string, timeout_seconds):
            return object()

        def fake_execute_scenario(*args, **kwargs):
            return make_result()

        try:
            mission_runner.open_mavlink_connection = fake_open_connection
            mission_runner.execute_scenario = fake_execute_scenario

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exit_code = mission_runner.main(
                    ["--execute-scenario", "--scenario", "scenarios/req_nav_001.yaml"]
                )
        finally:
            mission_runner.open_mavlink_connection = original_open_connection
            mission_runner.execute_scenario = original_execute_scenario

        self.assertEqual(exit_code, 0)
        self.assertIn("Loaded scenario: REQ-NAV-001", output.getvalue())
        self.assertIn("REQ-NAV-001: PASS", output.getvalue())

    def test_scenario_fail_returns_exit_code_one(self):
        original_open_connection = mission_runner.open_mavlink_connection
        original_execute_scenario = mission_runner.execute_scenario

        def fake_open_connection(connection_string, timeout_seconds):
            return object()

        def fake_execute_scenario(*args, **kwargs):
            return make_result(remained_armed_during_outage=False)

        try:
            mission_runner.open_mavlink_connection = fake_open_connection
            mission_runner.execute_scenario = fake_execute_scenario

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exit_code = mission_runner.main(
                    ["--execute-scenario", "--scenario", "scenarios/req_nav_001.yaml"]
                )
        finally:
            mission_runner.open_mavlink_connection = original_open_connection
            mission_runner.execute_scenario = original_execute_scenario

        self.assertEqual(exit_code, 1)
        self.assertIn("Loaded scenario: REQ-NAV-001", output.getvalue())
        self.assertIn("REQ-NAV-001: FAIL", output.getvalue())


if __name__ == "__main__":
    unittest.main()
