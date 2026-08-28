"""Scenario schema tests for trusted Chunk 10 trigger types."""

from __future__ import annotations

import unittest

from src import scenario


def base_scenario(trigger):
    return {
        "requirement": {"id": "REQ-NAV-001", "text": "text"},
        "mission": {"path": "scenarios/basic_auto_mission.waypoints"},
        "trigger": trigger,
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
    }


class ScenarioChunk10Tests(unittest.TestCase):
    def test_valid_flight_phase_scenario_loads(self):
        result = scenario.validate_scenario_data(
            base_scenario({"type": "flight_phase", "phase": "landing"})
        )

        self.assertEqual("flight_phase", result.trigger.type)
        self.assertEqual("landing", result.trigger.phase)

    def test_valid_between_waypoints_scenario_loads(self):
        result = scenario.validate_scenario_data(
            base_scenario(
                {
                    "type": "between_waypoints",
                    "from_sequence": 2,
                    "to_sequence": 3,
                    "progress_fraction": 0.5,
                }
            )
        )

        self.assertEqual("between_waypoints", result.trigger.type)
        self.assertEqual(0.5, result.trigger.progress_fraction)

    def test_valid_waypoint_transition_scenario_loads(self):
        result = scenario.validate_scenario_data(
            base_scenario({"type": "waypoint_transition", "mission_sequence": 3})
        )

        self.assertEqual("waypoint_transition", result.trigger.type)
        self.assertEqual(3, result.trigger.mission_sequence)

    def test_backward_compatible_mission_sequence_scenario_loads(self):
        result = scenario.validate_scenario_data(
            base_scenario({"mission_sequence": 2})
        )

        self.assertEqual("mission_sequence", result.trigger.type)
        self.assertEqual(2, result.trigger.mission_sequence)

    def test_invalid_phase_rejected(self):
        with self.assertRaisesRegex(scenario.ScenarioValidationError, "flight phase"):
            scenario.validate_scenario_data(
                base_scenario({"type": "flight_phase", "phase": "hover"})
            )

    def test_invalid_progress_fraction_rejected(self):
        with self.assertRaisesRegex(scenario.ScenarioValidationError, "between 0 and 1"):
            scenario.validate_scenario_data(
                base_scenario(
                    {
                        "type": "between_waypoints",
                        "from_sequence": 2,
                        "to_sequence": 3,
                        "progress_fraction": 1.5,
                    }
                )
            )

    def test_missing_required_trigger_fields_rejected(self):
        with self.assertRaisesRegex(scenario.ScenarioValidationError, "from_sequence"):
            scenario.validate_scenario_data(
                base_scenario({"type": "between_waypoints", "to_sequence": 3})
            )

    def test_unsupported_trigger_rejected(self):
        with self.assertRaisesRegex(scenario.ScenarioValidationError, "Unsupported trigger"):
            scenario.validate_scenario_data(
                base_scenario({"type": "elapsed_time", "seconds": 5})
            )


if __name__ == "__main__":
    unittest.main()
