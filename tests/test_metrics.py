"""Unit tests for deterministic requirement evaluation metrics."""

from __future__ import annotations

import contextlib
import importlib
import io
import unittest
from types import SimpleNamespace


metrics = importlib.import_module("src.metrics")
mission_runner = importlib.import_module("src.mission_runner")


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
    outage_result = overrides.pop("outage_result", make_outage_result())
    values = {
        "mission_item_count": 6,
        "outage_result": outage_result,
        "outage_trigger_sequence": 2,
        "mode_after_recovery": "AUTO",
        "remained_armed_during_outage": True,
        "mission_progress_after_recovery": (3, 4, 5),
        "final_sequence_observed": 5,
        "eventually_disarmed": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def criterion_by_name(evaluation, name):
    """Return one criterion by display name."""
    for criterion in evaluation.criteria:
        if criterion.name == name:
            return criterion

    raise AssertionError(f"criterion {name!r} not found")


class ReqNav001EvaluationTests(unittest.TestCase):
    def test_complete_nominal_result_passes(self):
        evaluation = metrics.evaluate_req_nav_001(make_result())

        self.assertEqual(evaluation.requirement_id, "REQ-NAV-001")
        self.assertTrue(evaluation.passed)
        self.assertTrue(all(criterion.passed for criterion in evaluation.criteria))
        self.assertIn("REQ-NAV-001: PASS", evaluation.summary)

    def test_gps_loss_not_observed_fails(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                outage_result=make_outage_result(
                    observed_loss_fix_type=3,
                )
            )
        )

        self.assertFalse(evaluation.passed)
        self.assertFalse(criterion_by_name(evaluation, "GPS loss observed").passed)

    def test_outage_shorter_than_requested_fails(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                outage_result=make_outage_result(
                    actual_outage_duration_seconds=4.99,
                )
            )
        )

        self.assertFalse(evaluation.passed)
        self.assertFalse(criterion_by_name(evaluation, "Outage duration").passed)

    def test_gps_not_restored_fails(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                outage_result=make_outage_result(
                    gps_restored=False,
                )
            )
        )

        self.assertFalse(evaluation.passed)
        self.assertFalse(criterion_by_name(evaluation, "GPS recovery").passed)

    def test_recovered_fix_type_below_three_fails(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                outage_result=make_outage_result(
                    recovered_fix_type=2,
                )
            )
        )

        self.assertFalse(evaluation.passed)
        self.assertFalse(criterion_by_name(evaluation, "GPS recovery").passed)

    def test_recovered_satellites_zero_fails(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                outage_result=make_outage_result(
                    recovered_satellites=0,
                )
            )
        )

        self.assertFalse(evaluation.passed)
        self.assertFalse(criterion_by_name(evaluation, "GPS recovery").passed)

    def test_vehicle_did_not_remain_armed_during_outage_fails(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                remained_armed_during_outage=False,
            )
        )

        self.assertFalse(evaluation.passed)
        self.assertFalse(
            criterion_by_name(evaluation, "Vehicle remained controlled").passed
        )

    def test_mission_did_not_advance_after_recovery_fails(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                mission_progress_after_recovery=(2,),
            )
        )

        self.assertFalse(evaluation.passed)
        self.assertFalse(criterion_by_name(evaluation, "Mission resumed").passed)

    def test_eventual_disarm_not_observed_fails(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                eventually_disarmed=False,
            )
        )

        self.assertFalse(evaluation.passed)
        self.assertFalse(criterion_by_name(evaluation, "Safe completion").passed)

    def test_missing_or_empty_post_recovery_progress_fails(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                mission_progress_after_recovery=(),
            )
        )

        self.assertFalse(evaluation.passed)
        mission_resumed = criterion_by_name(evaluation, "Mission resumed")
        self.assertFalse(mission_resumed.passed)
        self.assertEqual(mission_resumed.observed, "not observed")

    def test_overall_pass_only_when_all_criteria_pass(self):
        nominal_evaluation = metrics.evaluate_req_nav_001(make_result())
        failing_evaluation = metrics.evaluate_req_nav_001(
            make_result(
                outage_result=make_outage_result(
                    observed_loss_fix_type=3,
                    actual_outage_duration_seconds=4.0,
                ),
                eventually_disarmed=False,
            )
        )

        self.assertEqual(
            nominal_evaluation.passed,
            all(criterion.passed for criterion in nominal_evaluation.criteria),
        )
        self.assertEqual(
            failing_evaluation.passed,
            all(criterion.passed for criterion in failing_evaluation.criteria),
        )
        self.assertFalse(failing_evaluation.passed)


class ReqNav001CliIntegrationTests(unittest.TestCase):
    def test_requirement_pass_returns_exit_code_zero(self):
        original_open_connection = mission_runner.open_mavlink_connection
        original_execute = mission_runner.execute_auto_mission_with_gps_outage

        def fake_open_connection(connection_string, timeout_seconds):
            return object()

        def fake_execute_auto_mission_with_gps_outage(*args, **kwargs):
            return make_result()

        try:
            mission_runner.open_mavlink_connection = fake_open_connection
            mission_runner.execute_auto_mission_with_gps_outage = (
                fake_execute_auto_mission_with_gps_outage
            )

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exit_code = mission_runner.main(["--execute-gps-outage"])
        finally:
            mission_runner.open_mavlink_connection = original_open_connection
            mission_runner.execute_auto_mission_with_gps_outage = original_execute

        self.assertEqual(exit_code, 0)
        self.assertIn("Experiment completed", output.getvalue())
        self.assertIn("REQ-NAV-001: PASS", output.getvalue())

    def test_requirement_fail_returns_exit_code_one(self):
        original_open_connection = mission_runner.open_mavlink_connection
        original_execute = mission_runner.execute_auto_mission_with_gps_outage

        def fake_open_connection(connection_string, timeout_seconds):
            return object()

        def fake_execute_auto_mission_with_gps_outage(*args, **kwargs):
            return make_result(remained_armed_during_outage=False)

        try:
            mission_runner.open_mavlink_connection = fake_open_connection
            mission_runner.execute_auto_mission_with_gps_outage = (
                fake_execute_auto_mission_with_gps_outage
            )

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exit_code = mission_runner.main(["--execute-gps-outage"])
        finally:
            mission_runner.open_mavlink_connection = original_open_connection
            mission_runner.execute_auto_mission_with_gps_outage = original_execute

        self.assertEqual(exit_code, 1)
        self.assertIn("Experiment completed", output.getvalue())
        self.assertIn("REQ-NAV-001: FAIL", output.getvalue())


if __name__ == "__main__":
    unittest.main()
