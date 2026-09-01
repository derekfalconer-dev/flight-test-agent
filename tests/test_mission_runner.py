"""Unit tests for bounded basic MAVLink mission runner behavior."""

from __future__ import annotations

import builtins
import importlib
import unittest
from types import SimpleNamespace


mission_runner = importlib.import_module("src.mission_runner")


class FakeMessage:
    """Simple MAVLink-like message with arbitrary attributes."""

    def __init__(self, **attributes):
        for name, value in attributes.items():
            setattr(self, name, value)

    def get_type(self):
        return getattr(self, "message_type", None)


class FakeMavSender:
    """Small fake MAVLink sender recording state-changing requests."""

    def __init__(self):
        self.set_mode_calls = []
        self.command_long_calls = []

    def set_mode_send(self, target_system, base_mode, custom_mode):
        self.set_mode_calls.append(
            {
                "target_system": target_system,
                "base_mode": base_mode,
                "custom_mode": custom_mode,
            }
        )

    def command_long_send(
        self,
        target_system,
        target_component,
        command,
        confirmation,
        param1,
        param2,
        param3,
        param4,
        param5,
        param6,
        param7,
    ):
        self.command_long_calls.append(
            {
                "target_system": target_system,
                "target_component": target_component,
                "command": command,
                "confirmation": confirmation,
                "param1": param1,
                "param2": param2,
                "param3": param3,
                "param4": param4,
                "param5": param5,
                "param6": param6,
                "param7": param7,
            }
        )


class FakeConnection:
    """Small fake pymavlink connection with deterministic recv_match behavior."""

    def __init__(self, messages_by_type=None, mode_mapping=None):
        self.target_system = 7
        self.target_component = 8
        self.mav = FakeMavSender()
        self._mode_mapping = mode_mapping or {}
        self.messages_by_type = {
            message_type: list(messages)
            for message_type, messages in (messages_by_type or {}).items()
        }
        self.recv_match_calls = []

    def mode_mapping(self):
        return self._mode_mapping

    def recv_match(self, type, blocking, timeout):
        self.recv_match_calls.append(
            {
                "type": type,
                "blocking": blocking,
                "timeout": timeout,
            }
        )
        if isinstance(type, list):
            for message_type in type:
                messages = self.messages_by_type.get(message_type, [])
                if messages:
                    return messages.pop(0)
            return None

        messages = self.messages_by_type.get(type, [])
        return messages.pop(0) if messages else None


class MissionRunnerTests(unittest.TestCase):
    def test_trusted_trigger_from_definition_uses_top_level_trigger_imports(self):
        original_import = builtins.__import__
        attempted_src_trigger_imports = []

        def fail_src_trigger_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "src.triggers":
                attempted_src_trigger_imports.append(name)
                raise ModuleNotFoundError("No module named 'src'")

            return original_import(name, globals, locals, fromlist, level)

        try:
            builtins.__import__ = fail_src_trigger_import

            mission_sequence_trigger = mission_runner._trusted_trigger_from_definition(
                SimpleNamespace(type="mission_sequence", mission_sequence=3),
                outage_trigger_sequence=2,
            )
            flight_phase_trigger = mission_runner._trusted_trigger_from_definition(
                SimpleNamespace(type="flight_phase", phase="cruise"),
                outage_trigger_sequence=2,
            )
            between_waypoints_trigger = mission_runner._trusted_trigger_from_definition(
                SimpleNamespace(
                    type="between_waypoints",
                    from_sequence=2,
                    to_sequence=3,
                    progress_fraction=0.5,
                ),
                outage_trigger_sequence=2,
            )
            waypoint_transition_trigger = mission_runner._trusted_trigger_from_definition(
                SimpleNamespace(type="waypoint_transition", mission_sequence=4),
                outage_trigger_sequence=2,
            )
        finally:
            builtins.__import__ = original_import

        self.assertEqual(attempted_src_trigger_imports, [])
        self.assertIsInstance(mission_sequence_trigger, mission_runner.MissionSequenceTrigger)
        self.assertIsInstance(flight_phase_trigger, mission_runner.FlightPhaseTrigger)
        self.assertIsInstance(between_waypoints_trigger, mission_runner.BetweenWaypointsTrigger)
        self.assertIsInstance(
            waypoint_transition_trigger,
            mission_runner.WaypointTransitionTrigger,
        )

    def test_unknown_flight_mode_is_rejected(self):
        connection = FakeConnection(mode_mapping={"GUIDED": 4})

        with self.assertRaisesRegex(
            mission_runner.UnknownFlightModeError,
            "Unknown flight mode",
        ):
            mission_runner.set_mode(connection, "AUTO", timeout_seconds=0.1)

        self.assertEqual(connection.mav.set_mode_calls, [])

    def test_mode_transition_is_confirmed_from_heartbeat(self):
        connection = FakeConnection(
            messages_by_type={
                "HEARTBEAT": [
                    FakeMessage(custom_mode=0),
                    FakeMessage(custom_mode=4),
                ],
            },
            mode_mapping={"STABILIZE": 0, "GUIDED": 4},
        )

        mission_runner.set_mode(connection, "GUIDED", timeout_seconds=0.1)

        self.assertEqual(
            connection.mav.set_mode_calls,
            [
                {
                    "target_system": 7,
                    "base_mode": mission_runner.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                    "custom_mode": 4,
                }
            ],
        )
        self.assertEqual(
            [call["type"] for call in connection.recv_match_calls],
            ["HEARTBEAT", "HEARTBEAT"],
        )

    def test_mode_timeout_raises_clear_exception(self):
        connection = FakeConnection(
            messages_by_type={
                "HEARTBEAT": [FakeMessage(custom_mode=0)],
            },
            mode_mapping={"STABILIZE": 0, "GUIDED": 4},
        )

        with self.assertRaisesRegex(
            mission_runner.MissionTimeoutError,
            "Flight mode GUIDED was not confirmed",
        ):
            mission_runner.set_mode(connection, "GUIDED", timeout_seconds=0.1)

    def test_arm_command_is_sent_correctly(self):
        connection = FakeConnection(
            messages_by_type={
                "HEARTBEAT": [
                    FakeMessage(base_mode=mission_runner.MAV_MODE_FLAG_SAFETY_ARMED),
                ],
            },
        )

        mission_runner.arm_vehicle(connection, timeout_seconds=0.1)

        self.assertEqual(len(connection.mav.command_long_calls), 1)
        command = connection.mav.command_long_calls[0]
        self.assertEqual(command["target_system"], 7)
        self.assertEqual(command["target_component"], 8)
        self.assertEqual(command["command"], mission_runner.MAV_CMD_COMPONENT_ARM_DISARM)
        self.assertEqual(command["confirmation"], 0)
        self.assertEqual(command["param1"], 1)

    def test_arming_is_confirmed_from_heartbeat_armed_bit(self):
        connection = FakeConnection(
            messages_by_type={
                "HEARTBEAT": [
                    FakeMessage(base_mode=0),
                    FakeMessage(base_mode=mission_runner.MAV_MODE_FLAG_SAFETY_ARMED),
                ],
            },
        )

        mission_runner.arm_vehicle(connection, timeout_seconds=0.1)

        self.assertEqual(
            [call["type"] for call in connection.recv_match_calls],
            ["HEARTBEAT", "HEARTBEAT"],
        )

    def test_arm_timeout_raises_clear_exception(self):
        connection = FakeConnection(
            messages_by_type={
                "HEARTBEAT": [FakeMessage(base_mode=0)],
            },
        )

        with self.assertRaisesRegex(
            mission_runner.MissionTimeoutError,
            "Vehicle arming was not confirmed",
        ):
            mission_runner.arm_vehicle(connection, timeout_seconds=0.1)

    def test_takeoff_rejects_zero_or_negative_altitude(self):
        for target_altitude_m in (0, -1):
            with self.subTest(target_altitude_m=target_altitude_m):
                connection = FakeConnection()

                with self.assertRaisesRegex(ValueError, "target_altitude_m"):
                    mission_runner.takeoff(
                        connection,
                        target_altitude_m,
                        timeout_seconds=0.1,
                    )

                self.assertEqual(connection.mav.command_long_calls, [])

    def test_takeoff_command_uses_requested_altitude(self):
        connection = FakeConnection(
            messages_by_type={
                "GLOBAL_POSITION_INT": [FakeMessage(relative_alt=9000)],
            },
        )

        mission_runner.takeoff(connection, 10.0, timeout_seconds=0.1)

        self.assertEqual(len(connection.mav.command_long_calls), 1)
        command = connection.mav.command_long_calls[0]
        self.assertEqual(command["command"], mission_runner.MAV_CMD_NAV_TAKEOFF)
        self.assertEqual(command["param7"], 10.0)

    def test_altitude_success_uses_global_position_int_relative_alt(self):
        connection = FakeConnection(
            messages_by_type={
                "GLOBAL_POSITION_INT": [
                    FakeMessage(relative_alt=8000),
                    FakeMessage(relative_alt=9000),
                ],
            },
        )

        confirmed_altitude_m = mission_runner.takeoff(connection, 10.0, timeout_seconds=0.1)

        self.assertEqual(confirmed_altitude_m, 9.0)
        self.assertEqual(
            [call["type"] for call in connection.recv_match_calls],
            ["GLOBAL_POSITION_INT", "GLOBAL_POSITION_INT"],
        )

    def test_altitude_is_converted_from_millimeters_to_meters(self):
        connection = FakeConnection(
            messages_by_type={
                "GLOBAL_POSITION_INT": [FakeMessage(relative_alt=9500)],
            },
        )

        confirmed_altitude_m = mission_runner.takeoff(connection, 10.0, timeout_seconds=0.1)

        self.assertEqual(confirmed_altitude_m, 9.5)

    def test_takeoff_timeout_raises_clear_exception(self):
        connection = FakeConnection(
            messages_by_type={
                "GLOBAL_POSITION_INT": [FakeMessage(relative_alt=1000)],
            },
        )

        with self.assertRaisesRegex(
            mission_runner.MissionTimeoutError,
            "Takeoff altitude 10 m was not reached",
        ):
            mission_runner.takeoff(connection, 10.0, timeout_seconds=0.1)

    def test_land_mode_is_confirmed(self):
        connection = FakeConnection(
            messages_by_type={
                "HEARTBEAT": [FakeMessage(custom_mode=9)],
            },
            mode_mapping={"GUIDED": 4, "LAND": 9},
        )

        mission_runner.land_vehicle(connection, timeout_seconds=0.1)

        self.assertEqual(
            connection.mav.set_mode_calls,
            [
                {
                    "target_system": 7,
                    "base_mode": mission_runner.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                    "custom_mode": 9,
                }
            ],
        )

    def test_disarm_completion_is_confirmed_from_heartbeat(self):
        connection = FakeConnection(
            messages_by_type={
                "HEARTBEAT": [
                    FakeMessage(base_mode=mission_runner.MAV_MODE_FLAG_SAFETY_ARMED),
                    FakeMessage(base_mode=0),
                ],
            },
        )

        self.assertTrue(mission_runner.wait_until_disarmed(connection, timeout_seconds=0.1))

        self.assertEqual(
            [call["type"] for call in connection.recv_match_calls],
            ["HEARTBEAT", "HEARTBEAT"],
        )

    def test_gps_outage_uses_trigger_observation_before_injection(self):
        operations = []
        trigger_timeouts = []
        originals = (
            mission_runner.upload_mission,
            mission_runner.set_mode,
            mission_runner.arm_vehicle,
            mission_runner.takeoff,
            mission_runner.wait_for_trigger,
            mission_runner.inject_gps_outage,
            mission_runner._observe_recovery_heartbeat,
            mission_runner._observe_mission_progress_after_recovery,
            mission_runner.wait_until_disarmed,
        )

        class FakeOutage:
            pass
        FakeOutage.loss_observation = None
        FakeOutage.recovery_observation = None
        FakeOutage.duration_seconds = 5.0
        FakeOutage.restored_fix_type_parameter = 6.0

        class FakeObservation:
            mission_sequence = 2

        def fake_upload_mission(connection, mission_path, timeout_seconds=30.0):
            operations.append("upload")
            return 4

        def fake_set_mode(connection, mode_name, timeout_seconds=30.0):
            operations.append(f"set_mode:{mode_name}")

        def fake_arm_vehicle(connection, timeout_seconds=30.0):
            operations.append("arm")

        def fake_takeoff(connection, target_altitude_m, timeout_seconds=30.0):
            operations.append("takeoff")
            return target_altitude_m

        def fake_wait_for_trigger(*args, **kwargs):
            operations.append("trigger")
            trigger_timeouts.append(args[3])
            return FakeObservation()

        def fake_inject_gps_outage(*args, **kwargs):
            operations.append("inject")
            return FakeOutage()

        def fake_observe_recovery_heartbeat(connection, timeout_seconds):
            return "AUTO", True

        def fake_observe_progress(*args, **kwargs):
            return mission_runner.RecoveryProgressEvidence(
                trigger_type="mission_sequence",
                flight_phase=None,
                trigger_altitude_m=None,
                minimum_post_recovery_altitude_m=None,
                maximum_post_recovery_altitude_m=None,
                post_recovery_sequences=(3,),
                landed_observed=True,
                disarmed_observed=True,
            )

        def fake_wait_until_disarmed(connection, timeout_seconds=30.0):
            return True

        try:
            mission_runner.upload_mission = fake_upload_mission
            mission_runner.set_mode = fake_set_mode
            mission_runner.arm_vehicle = fake_arm_vehicle
            mission_runner.takeoff = fake_takeoff
            mission_runner.wait_for_trigger = fake_wait_for_trigger
            mission_runner.inject_gps_outage = fake_inject_gps_outage
            mission_runner._observe_recovery_heartbeat = fake_observe_recovery_heartbeat
            mission_runner._observe_mission_progress_after_recovery = fake_observe_progress
            mission_runner.wait_until_disarmed = fake_wait_until_disarmed

            result = mission_runner.execute_auto_mission_with_gps_outage(
                object(),
                "mission.waypoints",
                timeout_seconds=1.0,
            )
        finally:
            (
                mission_runner.upload_mission,
                mission_runner.set_mode,
                mission_runner.arm_vehicle,
                mission_runner.takeoff,
                mission_runner.wait_for_trigger,
                mission_runner.inject_gps_outage,
                mission_runner._observe_recovery_heartbeat,
                mission_runner._observe_mission_progress_after_recovery,
                mission_runner.wait_until_disarmed,
            ) = originals

        self.assertLess(operations.index("trigger"), operations.index("inject"))
        self.assertEqual(
            [mission_runner.DEFAULT_TRIGGER_TIMEOUT_SECONDS],
            trigger_timeouts,
        )
        self.assertEqual(2, result.outage_trigger_sequence)
        self.assertIsNotNone(result.trigger_observation)
        self.assertEqual((3,), result.recovery_progress_evidence.post_recovery_sequences)

    def test_recovery_progress_observer_captures_altitude_landing_and_disarm(self):
        connection = FakeConnection(
            messages_by_type={
                "GLOBAL_POSITION_INT": [
                    FakeMessage(message_type="GLOBAL_POSITION_INT", relative_alt=9000),
                    FakeMessage(message_type="GLOBAL_POSITION_INT", relative_alt=200),
                ],
                "HEARTBEAT": [
                    FakeMessage(
                        message_type="HEARTBEAT",
                        base_mode=0,
                    ),
                ],
            }
        )
        trigger_observation = SimpleNamespace(
            trigger_type="flight_phase",
            flight_phase="descent",
            relative_altitude_m=15.0,
        )

        evidence = mission_runner._observe_mission_progress_after_recovery(
            connection,
            previous_sequence=5,
            final_sequence=5,
            timeout_seconds=0.1,
            trigger_observation=trigger_observation,
        )

        self.assertEqual("flight_phase", evidence.trigger_type)
        self.assertEqual("descent", evidence.flight_phase)
        self.assertEqual(15.0, evidence.trigger_altitude_m)
        self.assertEqual(0.2, evidence.minimum_post_recovery_altitude_m)
        self.assertEqual(9.0, evidence.maximum_post_recovery_altitude_m)
        self.assertTrue(evidence.landed_observed)
        self.assertTrue(evidence.disarmed_observed)
        self.assertEqual((), evidence.post_recovery_sequences)

    def test_recovery_progress_observer_keeps_terminal_labels_out_of_sequences(self):
        connection = FakeConnection(
            messages_by_type={
                "GLOBAL_POSITION_INT": [
                    FakeMessage(message_type="GLOBAL_POSITION_INT", relative_alt=100),
                ],
                "HEARTBEAT": [
                    FakeMessage(message_type="HEARTBEAT", base_mode=0),
                ],
            }
        )

        evidence = mission_runner._observe_mission_progress_after_recovery(
            connection,
            previous_sequence=5,
            final_sequence=5,
            timeout_seconds=0.1,
            trigger_observation=SimpleNamespace(
                trigger_type="flight_phase",
                flight_phase="rtl",
                relative_altitude_m=10.0,
            ),
        )

        self.assertEqual(evidence.post_recovery_sequences, ())
        self.assertTrue(evidence.landed_observed)
        self.assertTrue(evidence.disarmed_observed)

    def test_execute_trusted_fault_dispatches_repeated_gps_loss(self):
        calls = []
        original = mission_runner.inject_repeated_gps_outage

        def fake_repeated(*args, **kwargs):
            calls.append((args, kwargs))
            return "repeated-result"

        try:
            mission_runner.inject_repeated_gps_outage = fake_repeated
            result = mission_runner.execute_trusted_fault(
                "connection",
                SimpleNamespace(
                    type="repeated_gps_loss",
                    duration_seconds=5.0,
                    count=3,
                    recovery_interval_seconds=30.0,
                ),
                timeout_seconds=1.0,
            )
        finally:
            mission_runner.inject_repeated_gps_outage = original

        self.assertEqual("repeated-result", result)
        self.assertEqual(("connection", 5.0, 3, 30.0, 1.0), calls[0][0])

    def test_execute_trusted_fault_dispatches_degraded_gps_recovery(self):
        calls = []
        original = mission_runner.inject_degraded_gps_recovery

        def fake_degraded(*args, **kwargs):
            calls.append((args, kwargs))
            return "degraded-result"

        try:
            mission_runner.inject_degraded_gps_recovery = fake_degraded
            result = mission_runner.execute_trusted_fault(
                "connection",
                SimpleNamespace(
                    type="degraded_gps_recovery",
                    duration_seconds=5.0,
                    degraded_fix_type=2,
                    degraded_duration_seconds=5.0,
                ),
                timeout_seconds=1.0,
            )
        finally:
            mission_runner.inject_degraded_gps_recovery = original

        self.assertEqual("degraded-result", result)
        self.assertEqual(("connection", 5.0, 2, 5.0, 1.0), calls[0][0])

    def test_run_basic_flight_executes_operations_in_required_order(self):
        operations = []
        originals = (
            mission_runner.set_mode,
            mission_runner.arm_vehicle,
            mission_runner.takeoff,
            mission_runner.land_vehicle,
            mission_runner.wait_until_disarmed,
        )

        def fake_set_mode(connection, mode_name, timeout_seconds=30.0):
            operations.append(("set_mode", mode_name, timeout_seconds))

        def fake_arm_vehicle(connection, timeout_seconds=30.0):
            operations.append(("arm_vehicle", timeout_seconds))

        def fake_takeoff(connection, target_altitude_m, timeout_seconds=30.0):
            operations.append(("takeoff", target_altitude_m, timeout_seconds))
            return 2.7

        def fake_land_vehicle(connection, timeout_seconds=30.0):
            operations.append(("land_vehicle", timeout_seconds))

        def fake_wait_until_disarmed(connection, timeout_seconds=30.0):
            operations.append(("wait_until_disarmed", timeout_seconds))
            return True

        try:
            mission_runner.set_mode = fake_set_mode
            mission_runner.arm_vehicle = fake_arm_vehicle
            mission_runner.takeoff = fake_takeoff
            mission_runner.land_vehicle = fake_land_vehicle
            mission_runner.wait_until_disarmed = fake_wait_until_disarmed

            result = mission_runner.run_basic_flight(
                object(),
                target_altitude_m=3.0,
                timeout_seconds=4.0,
            )
        finally:
            (
                mission_runner.set_mode,
                mission_runner.arm_vehicle,
                mission_runner.takeoff,
                mission_runner.land_vehicle,
                mission_runner.wait_until_disarmed,
            ) = originals

        self.assertEqual(
            operations,
            [
                ("set_mode", "GUIDED", 4.0),
                ("arm_vehicle", 4.0),
                ("takeoff", 3.0, 4.0),
                ("land_vehicle", 4.0),
                ("wait_until_disarmed", 4.0),
            ],
        )
        self.assertEqual(result.target_altitude_m, 3.0)
        self.assertEqual(result.peak_or_confirmed_altitude_m, 2.7)
        self.assertTrue(result.landed_and_disarmed)


if __name__ == "__main__":
    unittest.main()
