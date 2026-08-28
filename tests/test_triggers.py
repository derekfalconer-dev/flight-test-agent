"""Unit tests for deterministic trusted mission trigger evaluation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src import triggers
from src.telemetry import MAV_MODE_FLAG_SAFETY_ARMED, VehicleState


class FakeMessage:
    def __init__(self, message_type=None, **attributes):
        self.message_type = message_type
        for name, value in attributes.items():
            setattr(self, name, value)

    def get_type(self):
        return self.message_type


class FakeConnection:
    def __init__(self, messages, mode_mapping=None):
        self.messages = list(messages)
        self._mode_mapping = mode_mapping or {}
        self.recv_match_calls = []

    def mode_mapping(self):
        return self._mode_mapping

    def recv_match(self, type, blocking, timeout):
        self.recv_match_calls.append(
            {"type": type, "blocking": blocking, "timeout": timeout}
        )
        if not self.messages:
            return None

        if isinstance(type, list):
            for index, message in enumerate(self.messages):
                if message.get_type() in type:
                    return self.messages.pop(index)
            return None

        for index, message in enumerate(self.messages):
            if message.get_type() == type:
                return self.messages.pop(index)

        return None


def state(**overrides):
    data = {
        "armed": True,
        "mode": "AUTO",
        "relative_altitude_m": 10.0,
        "gps_fix_type": 3,
        "satellites_visible": 8,
        "climb_rate_mps": 0.0,
    }
    data.update(overrides)
    return VehicleState(**data)


def write_mission():
    temp_dir = tempfile.TemporaryDirectory()
    path = Path(temp_dir.name) / "mission.waypoints"
    path.write_text(
        "\n".join(
            [
                "QGC WPL 110",
                "0 1 0 16 0 0 0 0 47.0000000 8.0000000 0 1",
                "1 0 0 16 0 0 0 0 47.0000000 8.0000000 10 1",
                "2 0 0 16 0 0 0 0 47.0000000 8.0000000 10 1",
                "3 0 0 16 0 0 0 0 47.0000000 8.0100000 10 1",
            ]
        ),
        encoding="utf-8",
    )
    return temp_dir, path


class TriggerTests(unittest.TestCase):
    def test_mission_sequence_trigger_works_as_before(self):
        connection = FakeConnection(
            [
                FakeMessage("MISSION_CURRENT", seq=1),
                FakeMessage("MISSION_CURRENT", seq=2),
            ]
        )

        observation = triggers.wait_for_trigger(
            connection,
            triggers.MissionSequenceTrigger(2),
            "unused",
            timeout_seconds=0.1,
        )

        self.assertEqual(triggers.TRIGGER_MISSION_SEQUENCE, observation.trigger_type)
        self.assertEqual(2, observation.mission_sequence)

    def test_flight_phase_takeoff_predicate(self):
        self.assertTrue(
            triggers.flight_phase_matches(
                state(mode="GUIDED", relative_altitude_m=1.0, climb_rate_mps=1.0),
                triggers.PHASE_TAKEOFF,
            )
        )

    def test_flight_phase_climb_predicate(self):
        self.assertTrue(
            triggers.flight_phase_matches(
                state(relative_altitude_m=5.0, climb_rate_mps=1.0),
                triggers.PHASE_CLIMB,
            )
        )

    def test_flight_phase_cruise_predicate(self):
        self.assertTrue(
            triggers.flight_phase_matches(
                state(mode="AUTO", relative_altitude_m=10.0, climb_rate_mps=0.1),
                triggers.PHASE_CRUISE,
            )
        )

    def test_flight_phase_descent_predicate(self):
        self.assertTrue(
            triggers.flight_phase_matches(
                state(mode="AUTO", relative_altitude_m=8.0, climb_rate_mps=-1.0),
                triggers.PHASE_DESCENT,
            )
        )

    def test_flight_phase_landing_predicate(self):
        self.assertTrue(
            triggers.flight_phase_matches(
                state(mode="LAND", relative_altitude_m=1.0, climb_rate_mps=-0.5),
                triggers.PHASE_LANDING,
            )
        )

    def test_flight_phase_rtl_predicate(self):
        self.assertTrue(
            triggers.flight_phase_matches(
                state(mode="RTL", relative_altitude_m=10.0),
                triggers.PHASE_RTL,
            )
        )

    def test_vertical_speed_conversion_positive_up(self):
        self.assertEqual(2.5, triggers.climb_rate_mps_from_global_position_int_vz(-250))
        self.assertEqual(-1.0, triggers.climb_rate_mps_from_global_position_int_vz(100))

    def test_between_waypoints_progress_start_half_end_and_off_track(self):
        start = triggers.MissionWaypoint(2, 47.0, 8.0)
        end = triggers.MissionWaypoint(3, 47.0, 8.01)

        self.assertAlmostEqual(
            0.0,
            triggers.leg_progress_fraction(start, end, 47.0, 8.0),
            places=3,
        )
        self.assertAlmostEqual(
            0.5,
            triggers.leg_progress_fraction(start, end, 47.0, 8.005),
            places=2,
        )
        self.assertAlmostEqual(
            1.0,
            triggers.leg_progress_fraction(start, end, 47.0, 8.01),
            places=3,
        )
        self.assertAlmostEqual(
            0.5,
            triggers.leg_progress_fraction(start, end, 47.001, 8.005),
            places=2,
        )

    def test_between_waypoints_progress_is_clamped(self):
        start = triggers.MissionWaypoint(2, 47.0, 8.0)
        end = triggers.MissionWaypoint(3, 47.0, 8.01)

        self.assertEqual(0.0, triggers.leg_progress_fraction(start, end, 47.0, 7.99))
        self.assertEqual(1.0, triggers.leg_progress_fraction(start, end, 47.0, 8.02))

    def test_zero_length_leg_is_rejected_clearly(self):
        start = triggers.MissionWaypoint(2, 47.0, 8.0)
        end = triggers.MissionWaypoint(3, 47.0, 8.0)

        with self.assertRaisesRegex(triggers.TriggerConfigurationError, "zero length"):
            triggers.leg_progress_fraction(start, end, 47.0, 8.0)

    def test_between_waypoints_future_leg_geometry_does_not_fire_before_active_sequence(self):
        temp_dir, mission_path = write_mission()
        self.addCleanup(temp_dir.cleanup)
        connection = FakeConnection(
            [
                FakeMessage("GLOBAL_POSITION_INT", lat=470000000, lon=80050000),
                FakeMessage("MISSION_CURRENT", seq=1),
                FakeMessage("MISSION_CURRENT", seq=2),
                FakeMessage("GLOBAL_POSITION_INT", lat=470000000, lon=80050000),
            ]
        )

        observation = triggers.wait_for_trigger(
            connection,
            triggers.BetweenWaypointsTrigger(2, 3, 0.5),
            mission_path,
            timeout_seconds=0.1,
        )

        self.assertEqual(2, observation.mission_sequence)
        self.assertEqual(2, observation.mission_sequence)
        self.assertGreaterEqual(observation.progress_fraction, 0.5)
        self.assertEqual(4, len(connection.recv_match_calls))

    def test_between_waypoints_interleaved_messages_fire_after_active_progress(self):
        temp_dir, mission_path = write_mission()
        self.addCleanup(temp_dir.cleanup)
        connection = FakeConnection(
            [
                FakeMessage("MISSION_CURRENT", seq=1),
                FakeMessage("GLOBAL_POSITION_INT", lat=470000000, lon=80050000),
                FakeMessage("MISSION_CURRENT", seq=2),
                FakeMessage("GLOBAL_POSITION_INT", lat=470000000, lon=80025000),
                FakeMessage("GLOBAL_POSITION_INT", lat=470000000, lon=80051000),
            ]
        )

        observation = triggers.wait_for_trigger(
            connection,
            triggers.BetweenWaypointsTrigger(2, 3, 0.5),
            mission_path,
            timeout_seconds=0.1,
        )

        self.assertEqual(2, observation.mission_sequence)
        self.assertGreaterEqual(observation.progress_fraction, 0.5)
        self.assertLess(observation.progress_fraction, 0.6)
        self.assertEqual(5, len(connection.recv_match_calls))

    def test_between_waypoints_fails_if_mission_passes_leg_before_fraction(self):
        temp_dir, mission_path = write_mission()
        self.addCleanup(temp_dir.cleanup)
        connection = FakeConnection(
            [
                FakeMessage("MISSION_CURRENT", seq=2),
                FakeMessage("GLOBAL_POSITION_INT", lat=470000000, lon=80000000),
                FakeMessage("MISSION_CURRENT", seq=4),
                FakeMessage("GLOBAL_POSITION_INT", lat=470000000, lon=80050000),
            ]
        )

        with self.assertRaisesRegex(
            triggers.TriggerTimeoutError,
            "advanced beyond target leg",
        ):
            triggers.wait_for_trigger(
                connection,
                triggers.BetweenWaypointsTrigger(2, 3, 0.5),
                mission_path,
                timeout_seconds=0.1,
            )

    def test_between_waypoints_timeout_remains_bounded_while_waiting_for_leg(self):
        temp_dir, mission_path = write_mission()
        self.addCleanup(temp_dir.cleanup)
        connection = FakeConnection([FakeMessage("MISSION_CURRENT", seq=1)])

        with self.assertRaisesRegex(triggers.TriggerTimeoutError, "between_waypoints"):
            triggers.wait_for_trigger(
                connection,
                triggers.BetweenWaypointsTrigger(2, 3, 0.5),
                mission_path,
                timeout_seconds=0.001,
            )

    def test_between_waypoints_wait_uses_projected_progress(self):
        temp_dir, mission_path = write_mission()
        self.addCleanup(temp_dir.cleanup)
        connection = FakeConnection(
            [
                FakeMessage("MISSION_CURRENT", seq=2),
                FakeMessage("GLOBAL_POSITION_INT", lat=470000000, lon=80010000),
                FakeMessage("GLOBAL_POSITION_INT", lat=470000000, lon=80050000),
            ]
        )

        observation = triggers.wait_for_trigger(
            connection,
            triggers.BetweenWaypointsTrigger(2, 3, 0.5),
            mission_path,
            timeout_seconds=0.1,
        )

        self.assertGreaterEqual(observation.progress_fraction, 0.5)

    def test_waypoint_transition_detects_transition_into_requested_sequence(self):
        connection = FakeConnection(
            [
                FakeMessage("MISSION_CURRENT", seq=2),
                FakeMessage("MISSION_CURRENT", seq=3),
            ]
        )

        observation = triggers.wait_for_trigger(
            connection,
            triggers.WaypointTransitionTrigger(3),
            "unused",
            timeout_seconds=0.1,
        )

        self.assertEqual(3, observation.mission_sequence)

    def test_waypoint_transition_does_not_trigger_before_transition(self):
        connection = FakeConnection([FakeMessage("MISSION_CURRENT", seq=3)])

        with self.assertRaisesRegex(triggers.TriggerTimeoutError, "waypoint_transition"):
            triggers.wait_for_trigger(
                connection,
                triggers.WaypointTransitionTrigger(3),
                "unused",
                timeout_seconds=0.001,
            )

    def test_waypoint_transition_timeout_is_bounded(self):
        connection = FakeConnection([FakeMessage("MISSION_CURRENT", seq=1)])

        with self.assertRaisesRegex(triggers.TriggerTimeoutError, "Last observed"):
            triggers.wait_for_trigger(
                connection,
                triggers.WaypointTransitionTrigger(3),
                "unused",
                timeout_seconds=0.001,
            )

    def test_flight_phase_wait_returns_observation(self):
        connection = FakeConnection(
            [
                FakeMessage(
                    "HEARTBEAT",
                    base_mode=MAV_MODE_FLAG_SAFETY_ARMED,
                    custom_mode=4,
                ),
                FakeMessage("GLOBAL_POSITION_INT", relative_alt=1000, vz=-100),
            ],
            mode_mapping={"GUIDED": 4},
        )

        observation = triggers.wait_for_trigger(
            connection,
            triggers.FlightPhaseTrigger("takeoff"),
            "unused",
            timeout_seconds=0.1,
        )

        self.assertEqual("takeoff", observation.flight_phase)
        self.assertEqual("GUIDED", observation.mode)


if __name__ == "__main__":
    unittest.main()
