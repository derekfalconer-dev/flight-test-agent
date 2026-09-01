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


def make_recovery_evidence(**overrides):
    """Create deterministic synthetic post-recovery progress evidence."""
    values = {
        "trigger_type": "mission_sequence",
        "flight_phase": None,
        "trigger_altitude_m": None,
        "minimum_post_recovery_altitude_m": None,
        "maximum_post_recovery_altitude_m": None,
        "post_recovery_sequences": (3, 4, 5),
        "landed_observed": True,
        "disarmed_observed": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def make_repeated_outage_result(count=3):
    """Create deterministic repeated GPS outage evidence."""
    return SimpleNamespace(
        events=tuple(make_outage_result() for _ in range(count)),
        requested_count=count,
        completed_count=count,
        recovery_interval_seconds=30.0,
    )


def make_degraded_outage_result():
    """Create deterministic degraded GPS recovery evidence."""
    return SimpleNamespace(
        original_fix_type_parameter=6.0,
        injected_fix_type_parameter=1.0,
        restored_fix_type_parameter=6.0,
        loss_observation=SimpleNamespace(fix_type=1, satellites_visible=0),
        degraded_observation=SimpleNamespace(fix_type=2, satellites_visible=4),
        final_recovery_observation=SimpleNamespace(fix_type=6, satellites_visible=10),
        requested_loss_duration_seconds=5.0,
        actual_loss_duration_seconds=5.0,
        degraded_fix_type_parameter=2.0,
        requested_degraded_duration_seconds=5.0,
        actual_degraded_duration_seconds=5.0,
        gps_restored=True,
    )


def make_result(**overrides):
    """Create a deterministic synthetic AUTO mission GPS outage result."""
    outage_result = overrides.pop("outage_result", make_outage_result())
    values = {
        "mission_item_count": 6,
        "outage_result": outage_result,
        "outage_trigger_sequence": 2,
        "mode_after_recovery": "AUTO",
        "remained_armed_during_outage": True,
        "recovery_progress_evidence": make_recovery_evidence(),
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

    def test_repeated_gps_loss_evaluates_each_event(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(outage_result=make_repeated_outage_result())
        )

        self.assertTrue(evaluation.passed)
        self.assertTrue(criterion_by_name(evaluation, "Repeated GPS outage count").passed)
        self.assertTrue(criterion_by_name(evaluation, "GPS outage 1").passed)
        self.assertTrue(criterion_by_name(evaluation, "GPS outage 2").passed)
        self.assertTrue(criterion_by_name(evaluation, "GPS outage 3").passed)
        self.assertIn("GPS outage 3: PASS", evaluation.summary)

    def test_repeated_gps_loss_fails_when_any_event_fails(self):
        repeated = SimpleNamespace(
            events=(
                make_outage_result(),
                make_outage_result(observed_loss_fix_type=3),
                make_outage_result(),
            ),
            requested_count=3,
            completed_count=3,
            recovery_interval_seconds=30.0,
        )

        evaluation = metrics.evaluate_req_nav_001(make_result(outage_result=repeated))

        self.assertFalse(evaluation.passed)
        self.assertFalse(criterion_by_name(evaluation, "GPS outage 2").passed)

    def test_degraded_gps_recovery_evidence_passes(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(outage_result=make_degraded_outage_result())
        )

        self.assertTrue(evaluation.passed)
        self.assertTrue(criterion_by_name(evaluation, "Initial GPS loss").passed)
        self.assertTrue(criterion_by_name(evaluation, "Initial GPS loss duration").passed)
        self.assertTrue(criterion_by_name(evaluation, "Degraded GPS recovery phase").passed)
        self.assertTrue(
            criterion_by_name(evaluation, "Degraded GPS recovery duration").passed
        )
        self.assertTrue(criterion_by_name(evaluation, "Final GPS recovery").passed)

    def test_degraded_gps_recovery_fails_without_degraded_interval(self):
        degraded = make_degraded_outage_result()
        degraded.actual_degraded_duration_seconds = 4.0

        evaluation = metrics.evaluate_req_nav_001(make_result(outage_result=degraded))

        self.assertFalse(evaluation.passed)
        self.assertFalse(
            criterion_by_name(evaluation, "Degraded GPS recovery duration").passed
        )

    def test_missing_or_empty_post_recovery_progress_fails(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                mission_progress_after_recovery=(),
            )
        )

        self.assertFalse(evaluation.passed)
        mission_resumed = criterion_by_name(evaluation, "Mission resumed")
        self.assertFalse(mission_resumed.passed)
        self.assertEqual(
            mission_resumed.observed,
            "trigger mission sequence=2, post-recovery sequences=()",
        )

    def test_legacy_mission_sequence_result_still_passes_mission_resumed(self):
        evaluation = metrics.evaluate_req_nav_001(make_result())

        mission_resumed = criterion_by_name(evaluation, "Mission resumed")
        self.assertTrue(mission_resumed.passed)
        self.assertEqual(
            mission_resumed.observed,
            "trigger mission sequence=2, post-recovery sequences=(3, 4, 5)",
        )

    def test_between_waypoints_trigger_observation_passes_mission_resumed(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                outage_trigger_sequence=None,
                trigger_observation=SimpleNamespace(
                    trigger_type="between_waypoints",
                    mission_sequence=2,
                    progress_fraction=0.501,
                ),
                mission_progress_after_recovery=(4, 5),
            )
        )

        self.assertTrue(criterion_by_name(evaluation, "Mission resumed").passed)

    def test_waypoint_transition_trigger_observation_passes_mission_resumed(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                outage_trigger_sequence=None,
                trigger_observation=SimpleNamespace(
                    trigger_type="waypoint_transition",
                    mission_sequence=3,
                ),
                mission_progress_after_recovery=(4, 5),
            )
        )

        self.assertTrue(criterion_by_name(evaluation, "Mission resumed").passed)

    def test_missing_trigger_mission_sequence_evidence_fails_mission_resumed(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                outage_trigger_sequence=None,
                trigger_observation=SimpleNamespace(
                    trigger_type="flight_phase",
                    mission_sequence=None,
                    flight_phase="takeoff",
                ),
                mission_progress_after_recovery=(4, 5),
            )
        )

        post_fault_progress = criterion_by_name(evaluation, "Post-fault progress")
        self.assertFalse(evaluation.passed)
        self.assertFalse(post_fault_progress.passed)
        self.assertEqual(
            post_fault_progress.observed,
            (
                "trigger phase=takeoff, "
                "trigger altitude=not observed, "
                "minimum post-recovery altitude=not observed, "
                "maximum post-recovery altitude=not observed, "
                "post-recovery sequences=(3, 4, 5), "
                "landed=True, "
                "disarmed=True"
            ),
        )
        self.assertEqual(
            post_fault_progress.expected,
            (
                "vehicle remains armed and altitude increases by at least "
                "1 m or mission sequence advances"
            ),
        )

    def test_trigger_observation_takes_precedence_over_legacy_none(self):
        result = make_result(
            outage_trigger_sequence=None,
            trigger_observation=SimpleNamespace(
                trigger_type="between_waypoints",
                mission_sequence=2,
                progress_fraction=0.501,
            ),
            mission_progress_after_recovery=(4, 5),
        )

        self.assertEqual(metrics.resolve_trigger_mission_sequence(result), 2)
        self.assertTrue(
            criterion_by_name(
                metrics.evaluate_req_nav_001(result),
                "Mission resumed",
            ).passed
        )

    def test_trigger_observation_takes_precedence_over_inconsistent_legacy_value(self):
        result = make_result(
            outage_trigger_sequence=99,
            trigger_observation=SimpleNamespace(
                trigger_type="waypoint_transition",
                mission_sequence=3,
            ),
            mission_progress_after_recovery=(4, 5),
        )

        evaluation = metrics.evaluate_req_nav_001(result)
        mission_resumed = criterion_by_name(evaluation, "Mission resumed")

        self.assertEqual(metrics.resolve_trigger_mission_sequence(result), 3)
        self.assertTrue(mission_resumed.passed)
        self.assertEqual(
            mission_resumed.observed,
            "trigger mission sequence=3, post-recovery sequences=(4, 5)",
        )

    def test_live_style_between_waypoints_result_passes_overall(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                outage_trigger_sequence=None,
                trigger_observation=SimpleNamespace(
                    trigger_type="between_waypoints",
                    mission_sequence=2,
                    progress_fraction=0.501,
                ),
                mission_progress_after_recovery=(4, 5),
            )
        )

        self.assertTrue(evaluation.passed)

    def test_waypoint_transition_behavior_remains_sequence_based(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                outage_trigger_sequence=None,
                trigger_observation=SimpleNamespace(
                    trigger_type="waypoint_transition",
                    mission_sequence=3,
                ),
                recovery_progress_evidence=make_recovery_evidence(
                    trigger_type="waypoint_transition",
                    post_recovery_sequences=(4, 5),
                    landed_observed=False,
                    disarmed_observed=True,
                ),
                mission_progress_after_recovery=(4, 5),
            )
        )

        mission_resumed = criterion_by_name(evaluation, "Mission resumed")
        self.assertTrue(mission_resumed.passed)
        self.assertEqual(
            mission_resumed.observed,
            "trigger mission sequence=3, post-recovery sequences=(4, 5)",
        )

    def test_descent_phase_progress_passes_with_altitude_decrease(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                outage_trigger_sequence=None,
                trigger_observation=SimpleNamespace(
                    trigger_type="flight_phase",
                    flight_phase="descent",
                    mission_sequence=5,
                    relative_altitude_m=15.0,
                    mode="AUTO",
                ),
                recovery_progress_evidence=make_recovery_evidence(
                    trigger_type="flight_phase",
                    flight_phase="descent",
                    trigger_altitude_m=15.0,
                    minimum_post_recovery_altitude_m=8.0,
                    maximum_post_recovery_altitude_m=14.5,
                    post_recovery_sequences=(),
                    landed_observed=False,
                    disarmed_observed=True,
                ),
                mission_progress_after_recovery=(),
            )
        )

        progress = criterion_by_name(evaluation, "Post-fault progress")
        self.assertTrue(progress.passed)
        self.assertIn("trigger phase=descent", progress.observed)
        self.assertIn("minimum post-recovery altitude=8 m", progress.observed)
        self.assertIn("disarmed=True", progress.observed)

    def test_descent_phase_progress_fails_without_altitude_decrease(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                outage_trigger_sequence=None,
                trigger_observation=SimpleNamespace(
                    trigger_type="flight_phase",
                    flight_phase="descent",
                    mission_sequence=5,
                    relative_altitude_m=15.0,
                ),
                recovery_progress_evidence=make_recovery_evidence(
                    trigger_type="flight_phase",
                    flight_phase="descent",
                    trigger_altitude_m=15.0,
                    minimum_post_recovery_altitude_m=14.5,
                    maximum_post_recovery_altitude_m=15.0,
                    post_recovery_sequences=(),
                    landed_observed=False,
                    disarmed_observed=True,
                ),
                mission_progress_after_recovery=(),
            )
        )

        self.assertFalse(criterion_by_name(evaluation, "Post-fault progress").passed)

    def test_landing_phase_progress_passes_with_low_altitude_and_disarm(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                outage_trigger_sequence=None,
                trigger_observation=SimpleNamespace(
                    trigger_type="flight_phase",
                    flight_phase="landing",
                    mission_sequence=5,
                    relative_altitude_m=1.2,
                ),
                recovery_progress_evidence=make_recovery_evidence(
                    trigger_type="flight_phase",
                    flight_phase="landing",
                    trigger_altitude_m=1.2,
                    minimum_post_recovery_altitude_m=0.2,
                    maximum_post_recovery_altitude_m=1.0,
                    post_recovery_sequences=(),
                    landed_observed=True,
                    disarmed_observed=True,
                ),
                mission_progress_after_recovery=(),
            )
        )

        self.assertTrue(criterion_by_name(evaluation, "Post-fault progress").passed)

    def test_landing_phase_progress_fails_with_disarm_but_no_landing_evidence(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                outage_trigger_sequence=None,
                trigger_observation=SimpleNamespace(
                    trigger_type="flight_phase",
                    flight_phase="landing",
                    mission_sequence=5,
                    relative_altitude_m=1.2,
                ),
                recovery_progress_evidence=make_recovery_evidence(
                    trigger_type="flight_phase",
                    flight_phase="landing",
                    trigger_altitude_m=1.2,
                    minimum_post_recovery_altitude_m=0.8,
                    maximum_post_recovery_altitude_m=1.0,
                    post_recovery_sequences=(),
                    landed_observed=False,
                    disarmed_observed=True,
                ),
                mission_progress_after_recovery=(),
            )
        )

        self.assertFalse(criterion_by_name(evaluation, "Post-fault progress").passed)

    def test_rtl_terminal_sequence_passes_with_landing_and_disarm_without_later_sequence(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                outage_trigger_sequence=None,
                trigger_observation=SimpleNamespace(
                    trigger_type="flight_phase",
                    flight_phase="rtl",
                    mission_sequence=5,
                    relative_altitude_m=14.0,
                ),
                recovery_progress_evidence=make_recovery_evidence(
                    trigger_type="flight_phase",
                    flight_phase="rtl",
                    trigger_altitude_m=14.0,
                    minimum_post_recovery_altitude_m=0.2,
                    maximum_post_recovery_altitude_m=13.0,
                    post_recovery_sequences=(),
                    landed_observed=True,
                    disarmed_observed=True,
                ),
                mission_progress_after_recovery=(),
            )
        )

        self.assertTrue(criterion_by_name(evaluation, "Post-fault progress").passed)
        self.assertNotIn("sequence > 5", evaluation.summary)

    def test_rtl_phase_progress_fails_without_terminal_progress_evidence(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                outage_trigger_sequence=None,
                trigger_observation=SimpleNamespace(
                    trigger_type="flight_phase",
                    flight_phase="rtl",
                    mission_sequence=5,
                    relative_altitude_m=14.0,
                ),
                recovery_progress_evidence=make_recovery_evidence(
                    trigger_type="flight_phase",
                    flight_phase="rtl",
                    trigger_altitude_m=14.0,
                    minimum_post_recovery_altitude_m=13.0,
                    maximum_post_recovery_altitude_m=14.0,
                    post_recovery_sequences=(),
                    landed_observed=False,
                    disarmed_observed=False,
                ),
                mission_progress_after_recovery=(),
                eventually_disarmed=False,
            )
        )

        self.assertFalse(criterion_by_name(evaluation, "Post-fault progress").passed)

    def test_takeoff_phase_progress_passes_with_altitude_increase(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                trigger_observation=SimpleNamespace(
                    trigger_type="flight_phase",
                    flight_phase="takeoff",
                    mission_sequence=1,
                    relative_altitude_m=1.0,
                ),
                recovery_progress_evidence=make_recovery_evidence(
                    trigger_type="flight_phase",
                    flight_phase="takeoff",
                    trigger_altitude_m=1.0,
                    minimum_post_recovery_altitude_m=1.2,
                    maximum_post_recovery_altitude_m=3.0,
                    post_recovery_sequences=(),
                    landed_observed=False,
                    disarmed_observed=True,
                ),
                mission_progress_after_recovery=(),
            )
        )

        self.assertTrue(criterion_by_name(evaluation, "Post-fault progress").passed)

    def test_climb_phase_progress_fails_without_increase_or_mission_progress(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                trigger_observation=SimpleNamespace(
                    trigger_type="flight_phase",
                    flight_phase="climb",
                    mission_sequence=1,
                    relative_altitude_m=5.0,
                ),
                recovery_progress_evidence=make_recovery_evidence(
                    trigger_type="flight_phase",
                    flight_phase="climb",
                    trigger_altitude_m=5.0,
                    minimum_post_recovery_altitude_m=4.8,
                    maximum_post_recovery_altitude_m=5.4,
                    post_recovery_sequences=(),
                    landed_observed=False,
                    disarmed_observed=True,
                ),
                mission_progress_after_recovery=(),
            )
        )

        self.assertFalse(criterion_by_name(evaluation, "Post-fault progress").passed)

    def test_cruise_phase_progress_passes_with_later_mission_sequence(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                trigger_observation=SimpleNamespace(
                    trigger_type="flight_phase",
                    flight_phase="cruise",
                    mission_sequence=3,
                    relative_altitude_m=10.0,
                ),
                recovery_progress_evidence=make_recovery_evidence(
                    trigger_type="flight_phase",
                    flight_phase="cruise",
                    trigger_altitude_m=10.0,
                    post_recovery_sequences=(4,),
                    landed_observed=False,
                    disarmed_observed=True,
                ),
                mission_progress_after_recovery=(4,),
            )
        )

        self.assertTrue(criterion_by_name(evaluation, "Post-fault progress").passed)

    def test_missing_trigger_observation_remains_deterministic_and_safe(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                outage_trigger_sequence=None,
                trigger_observation=None,
                mission_progress_after_recovery=(4,),
            )
        )

        self.assertFalse(evaluation.passed)
        self.assertFalse(criterion_by_name(evaluation, "Mission resumed").passed)

    def test_recovery_progress_does_not_introduce_phantom_sequence_labels(self):
        evidence = make_recovery_evidence(
            trigger_type="flight_phase",
            flight_phase="rtl",
            post_recovery_sequences=(),
            landed_observed=True,
            disarmed_observed=True,
        )

        self.assertEqual(evidence.post_recovery_sequences, ())
        self.assertNotIn("landed", evidence.post_recovery_sequences)
        self.assertNotIn("disarmed", evidence.post_recovery_sequences)

    def test_summary_prints_trigger_observation_details_when_available(self):
        evaluation = metrics.evaluate_req_nav_001(
            make_result(
                outage_trigger_sequence=None,
                trigger_observation=SimpleNamespace(
                    trigger_type="between_waypoints",
                    mission_sequence=2,
                    progress_fraction=0.501,
                ),
                mission_progress_after_recovery=(4, 5),
            )
        )

        self.assertIn("Trigger:\n  between_waypoints", evaluation.summary)
        self.assertIn("  mission sequence: 2", evaluation.summary)
        self.assertIn("  progress: 0.501", evaluation.summary)
        self.assertIn(
            "observed trigger mission sequence=2, post-recovery sequences=(4, 5)",
            evaluation.summary,
        )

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
