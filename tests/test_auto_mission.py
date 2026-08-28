"""Unit tests for bounded AUTO MAVLink mission upload and execution."""

from __future__ import annotations

import importlib
import tempfile
import unittest
from pathlib import Path


mission_runner = importlib.import_module("src.mission_runner")


VALID_MISSION = """QGC WPL 110
0\t1\t0\t16\t0\t0\t0\t0\t-35.363262\t149.165237\t584\t1
1\t0\t3\t22\t0\t0\t0\t0\t-35.363262\t149.165237\t10\t1
2\t0\t3\t16\t0\t0\t0\t0\t-35.363000\t149.165237\t10\t1
3\t0\t3\t16\t0\t0\t0\t0\t-35.363000\t149.165600\t10\t1
4\t0\t3\t16\t0\t0\t0\t0\t-35.363262\t149.165600\t10\t1
5\t0\t3\t20\t0\t0\t0\t0\t0\t0\t0\t1
"""


class FakeMessage:
    """Simple MAVLink-like message with a type and arbitrary attributes."""

    def __init__(self, message_type, **attributes):
        self.message_type = message_type
        for name, value in attributes.items():
            setattr(self, name, value)

    def get_type(self):
        return self.message_type


class FakeMavSender:
    """Small fake MAVLink sender recording mission upload requests."""

    def __init__(self):
        self.clear_all_calls = []
        self.count_calls = []
        self.item_calls = []
        self.item_int_calls = []

    def mission_clear_all_send(self, target_system, target_component):
        self.clear_all_calls.append((target_system, target_component))

    def mission_count_send(self, target_system, target_component, count):
        self.count_calls.append((target_system, target_component, count))

    def mission_item_send(
        self,
        target_system,
        target_component,
        seq,
        frame,
        command,
        current,
        autocontinue,
        param1,
        param2,
        param3,
        param4,
        x,
        y,
        z,
    ):
        self.item_calls.append(
            {
                "target_system": target_system,
                "target_component": target_component,
                "seq": seq,
                "frame": frame,
                "command": command,
                "current": current,
                "autocontinue": autocontinue,
                "x": x,
                "y": y,
                "z": z,
            }
        )

    def mission_item_int_send(
        self,
        target_system,
        target_component,
        seq,
        frame,
        command,
        current,
        autocontinue,
        param1,
        param2,
        param3,
        param4,
        x,
        y,
        z,
    ):
        self.item_int_calls.append(
            {
                "target_system": target_system,
                "target_component": target_component,
                "seq": seq,
                "frame": frame,
                "command": command,
                "current": current,
                "autocontinue": autocontinue,
                "x": x,
                "y": y,
                "z": z,
            }
        )


class FakeConnection:
    """Small fake MAVLink connection with deterministic recv_match behavior."""

    def __init__(self, messages=None):
        self.target_system = 7
        self.target_component = 8
        self.mav = FakeMavSender()
        self.messages = list(messages or [])
        self.recv_match_calls = []

    def recv_match(self, type, blocking, timeout):
        self.recv_match_calls.append(
            {
                "type": type,
                "blocking": blocking,
                "timeout": timeout,
            }
        )
        if not self.messages:
            return None

        accepted_types = set(type) if isinstance(type, list) else {type}
        for index, message in enumerate(self.messages):
            if message.get_type() in accepted_types:
                return self.messages.pop(index)

        return None


def write_temp_mission(contents):
    temporary_directory = tempfile.TemporaryDirectory()
    path = Path(temporary_directory.name) / "mission.waypoints"
    path.write_text(contents, encoding="utf-8")
    return temporary_directory, path


class AutoMissionTests(unittest.TestCase):
    def test_valid_qgc_wpl_mission_parsing(self):
        temporary_directory, path = write_temp_mission(VALID_MISSION)
        self.addCleanup(temporary_directory.cleanup)

        items = mission_runner._parse_qgc_wpl_mission(path)

        self.assertEqual(len(items), 6)
        self.assertEqual(items[1].command, mission_runner.MAV_CMD_NAV_TAKEOFF)
        self.assertEqual(items[1].z, 10.0)
        self.assertEqual(items[5].command, mission_runner.MAV_CMD_NAV_RETURN_TO_LAUNCH)

    def test_malformed_mission_file_is_rejected(self):
        temporary_directory, path = write_temp_mission("not a qgc mission\n")
        self.addCleanup(temporary_directory.cleanup)

        with self.assertRaisesRegex(mission_runner.MissionFileError, "QGC WPL 110"):
            mission_runner._parse_qgc_wpl_mission(path)

    def test_upload_sends_clear_all_and_correct_mission_item_count(self):
        temporary_directory, path = write_temp_mission(VALID_MISSION)
        self.addCleanup(temporary_directory.cleanup)
        connection = FakeConnection(
            messages=[
                FakeMessage("MISSION_ACK", type=mission_runner.MAV_MISSION_ACCEPTED),  # clear ACK
                FakeMessage("MISSION_REQUEST", seq=0),
                FakeMessage("MISSION_REQUEST", seq=1),
                FakeMessage("MISSION_REQUEST", seq=2),
                FakeMessage("MISSION_REQUEST", seq=3),
                FakeMessage("MISSION_REQUEST", seq=4),
                FakeMessage("MISSION_REQUEST", seq=5),
                FakeMessage("MISSION_ACK", type=mission_runner.MAV_MISSION_ACCEPTED),  # upload ACK
            ]
        )

        count = mission_runner.upload_mission(connection, path, timeout_seconds=1.0)

        self.assertEqual(count, 6)
        self.assertEqual(connection.mav.clear_all_calls, [(7, 8)])
        self.assertEqual(connection.mav.count_calls, [(7, 8, 6)])

    def test_upload_responds_to_requested_sequence_number(self):
        temporary_directory, path = write_temp_mission(VALID_MISSION)
        self.addCleanup(temporary_directory.cleanup)
        connection = FakeConnection(
            messages=[
                FakeMessage("MISSION_ACK", type=mission_runner.MAV_MISSION_ACCEPTED),  # clear ACK
                FakeMessage("MISSION_REQUEST", seq=0),
                FakeMessage("MISSION_REQUEST", seq=1),
                FakeMessage("MISSION_REQUEST", seq=2),
                FakeMessage("MISSION_REQUEST", seq=3),
                FakeMessage("MISSION_REQUEST", seq=4),
                FakeMessage("MISSION_REQUEST", seq=5),
                FakeMessage("MISSION_ACK", type=mission_runner.MAV_MISSION_ACCEPTED),  # upload ACK
            ]
        )

        mission_runner.upload_mission(connection, path, timeout_seconds=1.0)

        self.assertEqual(
            [item["seq"] for item in connection.mav.item_calls],
            [0, 1, 2, 3, 4, 5],
        )

    def test_upload_handles_mission_request_int(self):
        temporary_directory, path = write_temp_mission(VALID_MISSION)
        self.addCleanup(temporary_directory.cleanup)
        connection = FakeConnection(
            messages=[
                FakeMessage("MISSION_ACK", type=mission_runner.MAV_MISSION_ACCEPTED),  # clear ACK
                FakeMessage("MISSION_REQUEST_INT", seq=0),
                FakeMessage("MISSION_REQUEST_INT", seq=1),
                FakeMessage("MISSION_REQUEST_INT", seq=2),
                FakeMessage("MISSION_REQUEST_INT", seq=3),
                FakeMessage("MISSION_REQUEST_INT", seq=4),
                FakeMessage("MISSION_REQUEST_INT", seq=5),
                FakeMessage("MISSION_ACK", type=mission_runner.MAV_MISSION_ACCEPTED),  # upload ACK
            ]
        )

        mission_runner.upload_mission(connection, path, timeout_seconds=1.0)

        self.assertEqual(
            [item["seq"] for item in connection.mav.item_int_calls],
            [0, 1, 2, 3, 4, 5],
        )
        self.assertEqual(connection.mav.item_int_calls[1]["x"], -353632620)
        self.assertEqual(connection.mav.item_int_calls[1]["y"], 1491652370)

    def test_successful_mission_ack_is_required(self):
        temporary_directory, path = write_temp_mission(VALID_MISSION)
        self.addCleanup(temporary_directory.cleanup)
        connection = FakeConnection(
            messages=[
                FakeMessage("MISSION_ACK", type=mission_runner.MAV_MISSION_ACCEPTED),
                FakeMessage("MISSION_REQUEST", seq=0),
                FakeMessage("MISSION_REQUEST", seq=1),
                FakeMessage("MISSION_REQUEST", seq=2),
                FakeMessage("MISSION_REQUEST", seq=3),
                FakeMessage("MISSION_REQUEST", seq=4),
                FakeMessage("MISSION_REQUEST", seq=5),
            ]
        )

        with self.assertRaisesRegex(mission_runner.MissionTimeoutError, "Mission upload"):
            mission_runner.upload_mission(connection, path, timeout_seconds=0.1)

    def test_failed_mission_ack_raises_clear_exception(self):
        temporary_directory, path = write_temp_mission(VALID_MISSION)
        self.addCleanup(temporary_directory.cleanup)
        connection = FakeConnection(
            messages=[
                FakeMessage("MISSION_ACK", type=mission_runner.MAV_MISSION_ACCEPTED),  # clear ACK
                FakeMessage("MISSION_REQUEST", seq=0),
                FakeMessage("MISSION_REQUEST", seq=1),
                FakeMessage("MISSION_REQUEST", seq=2),
                FakeMessage("MISSION_REQUEST", seq=3),
                FakeMessage("MISSION_REQUEST", seq=4),
                FakeMessage("MISSION_REQUEST", seq=5),
                FakeMessage("MISSION_ACK", type=1),  # upload rejected
            ]
        )

        with self.assertRaisesRegex(mission_runner.MissionUploadError, "rejected"):
            mission_runner.upload_mission(connection, path, timeout_seconds=1.0)

    def test_mission_upload_timeout_raises_clear_exception(self):
        temporary_directory, path = write_temp_mission(VALID_MISSION)
        self.addCleanup(temporary_directory.cleanup)
        connection = FakeConnection(
            messages=[
                FakeMessage("MISSION_ACK", type=mission_runner.MAV_MISSION_ACCEPTED),
            ]
        )

        with self.assertRaisesRegex(mission_runner.MissionTimeoutError, "Mission upload"):
            mission_runner.upload_mission(connection, path, timeout_seconds=0.1)

    def test_unexpected_mission_request_sequence_is_rejected(self):
        temporary_directory, path = write_temp_mission(VALID_MISSION)
        self.addCleanup(temporary_directory.cleanup)
        connection = FakeConnection(
            messages=[
                FakeMessage("MISSION_ACK", type=mission_runner.MAV_MISSION_ACCEPTED),
                FakeMessage("MISSION_REQUEST", seq=1),
            ]
        )

        with self.assertRaisesRegex(mission_runner.MissionUploadError, "Unexpected mission request"):
            mission_runner.upload_mission(connection, path, timeout_seconds=1.0)

    def test_mission_progress_tracks_sequence_numbers(self):
        connection = FakeConnection(
            messages=[
                FakeMessage("MISSION_CURRENT", seq=1),
                FakeMessage("MISSION_ITEM_REACHED", seq=2),
                FakeMessage("MISSION_CURRENT", seq=3),
                FakeMessage("MISSION_ITEM_REACHED", seq=3),
                FakeMessage("MISSION_CURRENT", seq=5),
            ]
        )

        reached_sequences = mission_runner._wait_for_auto_mission_progress(
            connection,
            mission_item_count=6,
            timeout_seconds=1.0,
        )

        self.assertEqual(reached_sequences, (2, 3))

    def test_at_least_one_waypoint_reached_is_required(self):
        connection = FakeConnection(
            messages=[
                FakeMessage("MISSION_CURRENT", seq=2),
                FakeMessage("MISSION_CURRENT", seq=5),
            ]
        )

        with self.assertRaisesRegex(mission_runner.MissionProgressError, "waypoint"):
            mission_runner._wait_for_auto_mission_progress(
                connection,
                mission_item_count=6,
                timeout_seconds=1.0,
            )

    def test_final_mission_progress_is_required(self):
        connection = FakeConnection(
            messages=[
                FakeMessage("MISSION_CURRENT", seq=2),
                FakeMessage("MISSION_ITEM_REACHED", seq=2),
            ]
        )

        with self.assertRaisesRegex(mission_runner.MissionTimeoutError, "final mission item"):
            mission_runner._wait_for_auto_mission_progress(
                connection,
                mission_item_count=6,
                timeout_seconds=0.1,
            )

    def test_execute_auto_mission_calls_operations_in_required_order(self):
        operations = []
        originals = (
            mission_runner.upload_mission,
            mission_runner.set_mode,
            mission_runner.arm_vehicle,
            mission_runner.takeoff,
            mission_runner._wait_for_auto_mission_progress,
            mission_runner.wait_until_disarmed,
        )

        def fake_upload_mission(connection, mission_path, timeout_seconds=30.0):
            operations.append(("upload_mission", mission_path, timeout_seconds))
            return 6

        def fake_set_mode(connection, mode_name, timeout_seconds=30.0):
            operations.append(("set_mode", mode_name, timeout_seconds))

        def fake_arm_vehicle(connection, timeout_seconds=30.0):
            operations.append(("arm_vehicle", timeout_seconds))

        def fake_takeoff(connection, target_altitude_m, timeout_seconds=30.0):
            operations.append(("takeoff", target_altitude_m, timeout_seconds))
            return target_altitude_m

        def fake_wait_for_progress(
            connection,
            mission_item_count,
            timeout_seconds,
            progress_callback=None,
        ):
            operations.append(("wait_for_progress", mission_item_count, timeout_seconds))
            return (2, 3, 4)

        def fake_wait_until_disarmed(connection, timeout_seconds=30.0):
            operations.append(("wait_until_disarmed", timeout_seconds))
            return True

        try:
            mission_runner.upload_mission = fake_upload_mission
            mission_runner.set_mode = fake_set_mode
            mission_runner.arm_vehicle = fake_arm_vehicle
            mission_runner.takeoff = fake_takeoff
            mission_runner._wait_for_auto_mission_progress = fake_wait_for_progress
            mission_runner.wait_until_disarmed = fake_wait_until_disarmed

            result = mission_runner.execute_auto_mission(
                object(),
                "mission.waypoints",
                takeoff_staging_altitude_m=3.0,
                timeout_seconds=4.0,
            )
        finally:
            (
                mission_runner.upload_mission,
                mission_runner.set_mode,
                mission_runner.arm_vehicle,
                mission_runner.takeoff,
                mission_runner._wait_for_auto_mission_progress,
                mission_runner.wait_until_disarmed,
            ) = originals

        self.assertEqual(
            operations,
            [
                ("upload_mission", "mission.waypoints", 4.0),
                ("set_mode", "GUIDED", 4.0),
                ("arm_vehicle", 4.0),
                ("takeoff", 3.0, 4.0),
                ("set_mode", "AUTO", 4.0),
                ("wait_for_progress", 6, 4.0),
                ("wait_until_disarmed", 4.0),
            ],
        )
        self.assertEqual(result.mission_item_count, 6)
        self.assertEqual(result.reached_sequences, (2, 3, 4))
        self.assertEqual(result.final_sequence, 5)
        self.assertTrue(result.completed)
        self.assertTrue(result.landed_and_disarmed)

    def test_auto_gps_outage_flow_waits_for_mission_sequence_trigger_before_injecting_failure(self):
        operations = []
        outage_result = mission_runner.GpsOutageResult(
            requested_duration_seconds=5.0,
            original_fix_type_parameter=6.0,
            injected_fix_type_parameter=1.0,
            restored_fix_type_parameter=6.0,
            observed_loss_fix_type=2,
            observed_loss_satellites=0,
            recovered_fix_type=3,
            recovered_satellites=8,
            gps_restored=True,
            actual_outage_duration_seconds=5.0,
        )
        originals = (
            mission_runner.upload_mission,
            mission_runner.set_mode,
            mission_runner.arm_vehicle,
            mission_runner.takeoff,
            mission_runner._wait_until_mission_sequence,
            mission_runner.inject_gps_outage,
            mission_runner._observe_recovery_heartbeat,
            mission_runner._observe_mission_progress_after_recovery,
            mission_runner.wait_until_disarmed,
        )

        def fake_upload_mission(connection, mission_path, timeout_seconds=30.0):
            operations.append(("upload_mission", mission_path, timeout_seconds))
            return 6

        def fake_set_mode(connection, mode_name, timeout_seconds=30.0):
            operations.append(("set_mode", mode_name, timeout_seconds))

        def fake_arm_vehicle(connection, timeout_seconds=30.0):
            operations.append(("arm_vehicle", timeout_seconds))

        def fake_takeoff(connection, target_altitude_m, timeout_seconds=30.0):
            operations.append(("takeoff", target_altitude_m, timeout_seconds))
            return target_altitude_m

        def fake_wait_until_mission_sequence(
            connection,
            trigger_sequence,
            timeout_seconds,
            progress_callback=None,
        ):
            operations.append(("wait_until_mission_sequence", trigger_sequence, timeout_seconds))
            return 2

        def fake_inject_gps_outage(
            connection,
            duration_seconds=5.0,
            timeout_seconds=30.0,
            *,
            injected_fix_type=1.0,
            progress_callback=None,
        ):
            operations.append(("inject_gps_outage", duration_seconds, timeout_seconds))
            return outage_result

        def fake_observe_recovery_heartbeat(connection, timeout_seconds):
            operations.append(("observe_recovery_heartbeat", timeout_seconds))
            return "AUTO", True

        def fake_observe_progress(
            connection,
            previous_sequence,
            final_sequence,
            timeout_seconds,
            trigger_observation=None,
            progress_callback=None,
        ):
            operations.append(
                ("observe_mission_progress_after_recovery", previous_sequence, final_sequence)
            )
            return mission_runner.RecoveryProgressEvidence(
                trigger_type=None,
                flight_phase=None,
                trigger_altitude_m=None,
                minimum_post_recovery_altitude_m=None,
                maximum_post_recovery_altitude_m=None,
                post_recovery_sequences=(3, 4, 5),
                landed_observed=True,
                disarmed_observed=True,
            )

        def fake_wait_until_disarmed(connection, timeout_seconds=30.0):
            operations.append(("wait_until_disarmed", timeout_seconds))
            return True

        try:
            mission_runner.upload_mission = fake_upload_mission
            mission_runner.set_mode = fake_set_mode
            mission_runner.arm_vehicle = fake_arm_vehicle
            mission_runner.takeoff = fake_takeoff
            mission_runner._wait_until_mission_sequence = fake_wait_until_mission_sequence
            mission_runner.inject_gps_outage = fake_inject_gps_outage
            mission_runner._observe_recovery_heartbeat = fake_observe_recovery_heartbeat
            mission_runner._observe_mission_progress_after_recovery = fake_observe_progress
            mission_runner.wait_until_disarmed = fake_wait_until_disarmed

            result = mission_runner.execute_auto_mission_with_gps_outage(
                object(),
                "mission.waypoints",
                outage_duration_seconds=5.0,
                takeoff_staging_altitude_m=3.0,
                timeout_seconds=4.0,
            )
        finally:
            (
                mission_runner.upload_mission,
                mission_runner.set_mode,
                mission_runner.arm_vehicle,
                mission_runner.takeoff,
                mission_runner._wait_until_mission_sequence,
                mission_runner.inject_gps_outage,
                mission_runner._observe_recovery_heartbeat,
                mission_runner._observe_mission_progress_after_recovery,
                mission_runner.wait_until_disarmed,
            ) = originals

        wait_operation = next(
            operation
            for operation in operations
            if operation[0] == "wait_until_mission_sequence" and operation[1] == 2
        )
        inject_operation = ("inject_gps_outage", 5.0, 4.0)
        observe_operation = next(
            operation
            for operation in operations
            if operation[0] == "observe_mission_progress_after_recovery"
        )

        self.assertEqual(
            wait_operation[2],
            mission_runner.DEFAULT_TRIGGER_TIMEOUT_SECONDS,
        )
        self.assertIn(inject_operation, operations)
        self.assertLess(
            operations.index(wait_operation),
            operations.index(inject_operation),
        )
        self.assertLess(
            operations.index(inject_operation),
            operations.index(observe_operation),
        )
        self.assertEqual(result.mission_item_count, 6)
        self.assertEqual(result.mode_after_recovery, "AUTO")
        self.assertTrue(result.remained_armed_during_outage)
        self.assertEqual(result.mission_progress_after_recovery, (3, 4, 5))
        self.assertEqual(result.final_sequence_observed, 5)
        self.assertTrue(result.eventually_disarmed)

    def test_no_gps_injection_occurs_before_mission_trigger(self):
        originals = (
            mission_runner.upload_mission,
            mission_runner.set_mode,
            mission_runner.arm_vehicle,
            mission_runner.takeoff,
            mission_runner._wait_until_mission_sequence,
            mission_runner.inject_gps_outage,
        )

        def fake_upload_mission(connection, mission_path, timeout_seconds=30.0):
            return 6

        def fake_set_mode(connection, mode_name, timeout_seconds=30.0):
            return None

        def fake_arm_vehicle(connection, timeout_seconds=30.0):
            return None

        def fake_takeoff(connection, target_altitude_m, timeout_seconds=30.0):
            return target_altitude_m

        def fake_wait_until_mission_sequence(*args, **kwargs):
            raise mission_runner.MissionTimeoutError("trigger not reached")

        def fail_if_called(*args, **kwargs):
            raise AssertionError("inject_gps_outage should not be called before trigger")

        try:
            mission_runner.upload_mission = fake_upload_mission
            mission_runner.set_mode = fake_set_mode
            mission_runner.arm_vehicle = fake_arm_vehicle
            mission_runner.takeoff = fake_takeoff
            mission_runner._wait_until_mission_sequence = fake_wait_until_mission_sequence
            mission_runner.inject_gps_outage = fail_if_called

            with self.assertRaisesRegex(mission_runner.MissionTimeoutError, "trigger"):
                mission_runner.execute_auto_mission_with_gps_outage(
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
                mission_runner._wait_until_mission_sequence,
                mission_runner.inject_gps_outage,
            ) = originals

    def test_existing_plain_auto_mission_flow_remains_unchanged_by_gps_outage_support(self):
        operations = []
        originals = (
            mission_runner.upload_mission,
            mission_runner.set_mode,
            mission_runner.arm_vehicle,
            mission_runner.takeoff,
            mission_runner._wait_for_auto_mission_progress,
            mission_runner.wait_until_disarmed,
            mission_runner.inject_gps_outage,
        )

        def fake_upload_mission(connection, mission_path, timeout_seconds=30.0):
            operations.append(("upload_mission", mission_path, timeout_seconds))
            return 6

        def fake_set_mode(connection, mode_name, timeout_seconds=30.0):
            operations.append(("set_mode", mode_name, timeout_seconds))

        def fake_arm_vehicle(connection, timeout_seconds=30.0):
            operations.append(("arm_vehicle", timeout_seconds))

        def fake_takeoff(connection, target_altitude_m, timeout_seconds=30.0):
            operations.append(("takeoff", target_altitude_m, timeout_seconds))
            return target_altitude_m

        def fake_wait_for_progress(
            connection,
            mission_item_count,
            timeout_seconds,
            progress_callback=None,
        ):
            operations.append(("wait_for_progress", mission_item_count, timeout_seconds))
            return (2, 3, 4)

        def fake_wait_until_disarmed(connection, timeout_seconds=30.0):
            operations.append(("wait_until_disarmed", timeout_seconds))
            return True

        def fail_if_called(*args, **kwargs):
            raise AssertionError("plain AUTO mission must not inject GPS outage")

        try:
            mission_runner.upload_mission = fake_upload_mission
            mission_runner.set_mode = fake_set_mode
            mission_runner.arm_vehicle = fake_arm_vehicle
            mission_runner.takeoff = fake_takeoff
            mission_runner._wait_for_auto_mission_progress = fake_wait_for_progress
            mission_runner.wait_until_disarmed = fake_wait_until_disarmed
            mission_runner.inject_gps_outage = fail_if_called

            mission_runner.execute_auto_mission(
                object(),
                "mission.waypoints",
                takeoff_staging_altitude_m=3.0,
                timeout_seconds=4.0,
            )
        finally:
            (
                mission_runner.upload_mission,
                mission_runner.set_mode,
                mission_runner.arm_vehicle,
                mission_runner.takeoff,
                mission_runner._wait_for_auto_mission_progress,
                mission_runner.wait_until_disarmed,
                mission_runner.inject_gps_outage,
            ) = originals

        self.assertEqual(
            operations,
            [
                ("upload_mission", "mission.waypoints", 4.0),
                ("set_mode", "GUIDED", 4.0),
                ("arm_vehicle", 4.0),
                ("takeoff", 3.0, 4.0),
                ("set_mode", "AUTO", 4.0),
                ("wait_for_progress", 6, 4.0),
                ("wait_until_disarmed", 4.0),
            ],
        )

    def test_no_execution_occurs_without_explicit_cli_execution_flag(self):
        original_open = mission_runner.open_mavlink_connection

        def fail_if_called(*args, **kwargs):
            raise AssertionError("open_mavlink_connection should not be called")

        try:
            mission_runner.open_mavlink_connection = fail_if_called
            exit_code = mission_runner.main([])
        finally:
            mission_runner.open_mavlink_connection = original_open

        self.assertEqual(exit_code, 0)


if __name__ == "__main__":
    unittest.main()
