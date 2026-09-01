"""Unit tests for SITL-specific GPS fault injection helpers."""

from __future__ import annotations

import importlib
import unittest


fault_injection = importlib.import_module("src.fault_injection")


class FakeMessage:
    """Simple MAVLink-like message with arbitrary attributes."""

    def __init__(self, **attributes):
        for name, value in attributes.items():
            setattr(self, name, value)


class FakeMavSender:
    """Small fake MAVLink sender recording PARAM_SET requests."""

    def __init__(self, operations):
        self.operations = operations
        self.param_set_calls = []

    def param_set_send(
        self,
        target_system,
        target_component,
        param_id,
        param_value,
        param_type,
    ):
        call = {
            "target_system": target_system,
            "target_component": target_component,
            "param_id": param_id,
            "param_value": param_value,
            "param_type": param_type,
        }
        self.param_set_calls.append(call)
        self.operations.append(("param_set", param_id, param_value, param_type))

    def param_request_read_send(
        self,
        target_system,
        target_component,
        param_id,
        param_index,
    ):
        self.operations.append(
            (
                "param_request_read",
                param_id,
                param_index,
            )
        )


class FakeConnection:
    """Small fake pymavlink connection with deterministic recv_match behavior."""

    def __init__(self, messages_by_type=None):
        self.target_system = 7
        self.target_component = 8
        self.operations = []
        self.mav = FakeMavSender(self.operations)
        self.messages_by_type = {
            message_type: list(messages)
            for message_type, messages in (messages_by_type or {}).items()
        }
        self.recv_match_calls = []

    def recv_match(self, type, blocking, timeout):
        self.recv_match_calls.append(
            {
                "type": type,
                "blocking": blocking,
                "timeout": timeout,
            }
        )
        self.operations.append(("recv_match", type))
        messages = self.messages_by_type.get(type, [])
        return messages.pop(0) if messages else None


class FakeTime:
    """Controllable monotonic clock for deterministic duration tests."""

    def __init__(self):
        self.now = 100.0

    def monotonic(self):
        return self.now

    def sleep(self, duration):
        self.now += duration


class FaultInjectionTests(unittest.TestCase):
    def test_sim_gps1_fix_type_parameter_set_request_is_sent_correctly(self):
        connection = FakeConnection(
            {
                "PARAM_VALUE": [
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=1.0),
                ],
            }
        )

        fault_injection.disable_simulated_gps(connection, timeout_seconds=1.0)

        self.assertEqual(
            connection.mav.param_set_calls,
            [
                {
                    "target_system": 7,
                    "target_component": 8,
                    "param_id": b"SIM_GPS1_FIXTYPE",
                    "param_value": 1.0,
                    "param_type": fault_injection.MAV_PARAM_TYPE_REAL32,
                }
            ],
        )

    def test_parameter_confirmation_is_required(self):
        connection = FakeConnection(
            {
                "PARAM_VALUE": [
                    FakeMessage(param_id="OTHER_PARAM", param_value=1.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=1.0),
                ],
            }
        )

        fault_injection.disable_simulated_gps(connection, timeout_seconds=1.0)

        self.assertEqual(
            [call["type"] for call in connection.recv_match_calls],
            ["PARAM_VALUE", "PARAM_VALUE"],
        )

    def test_parameter_confirmation_timeout_raises_clear_exception(self):
        connection = FakeConnection()

        with self.assertRaisesRegex(
            fault_injection.SimParameterTimeoutError,
            "SIM_GPS1_FIXTYPE",
        ):
            fault_injection.disable_simulated_gps(connection, timeout_seconds=0.1)

    def test_read_sim_parameter_sends_param_request_read_correctly(self):
        connection = FakeConnection(
            {
                "PARAM_VALUE": [
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=6.0),
                ],
            }
        )

        value = fault_injection.read_sim_parameter(
            connection,
            "SIM_GPS1_FIXTYPE",
            timeout_seconds=1.0,
        )

        self.assertEqual(value, 6.0)
        self.assertIn(
            ("param_request_read", b"SIM_GPS1_FIXTYPE", -1),
            connection.operations,
        )

    def test_read_sim_parameter_requires_matching_param_id(self):
        connection = FakeConnection(
            {
                "PARAM_VALUE": [
                    FakeMessage(param_id="OTHER_PARAM", param_value=4.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=6.0),
                ],
            }
        )

        value = fault_injection.read_sim_parameter(
            connection,
            "SIM_GPS1_FIXTYPE",
            timeout_seconds=1.0,
        )

        self.assertEqual(value, 6.0)
        self.assertEqual(
            [operation[0] for operation in connection.operations].count(
                "param_request_read"
            ),
            2,
        )

    def test_read_sim_parameter_timeout_is_bounded(self):
        connection = FakeConnection()

        with self.assertRaisesRegex(
            fault_injection.SimParameterTimeoutError,
            "SIM_GPS1_FIXTYPE",
        ):
            fault_injection.read_sim_parameter(
                connection,
                "SIM_GPS1_FIXTYPE",
                timeout_seconds=0.1,
            )

    def test_gps_loss_requires_fix_type_below_three(self):
        connection = FakeConnection(
            {
                "GPS_RAW_INT": [
                    FakeMessage(fix_type=3, satellites_visible=10),
                    FakeMessage(fix_type=2, satellites_visible=0),
                ],
            }
        )

        observation = fault_injection.wait_for_gps_loss(connection, timeout_seconds=1.0)

        self.assertEqual(observation.fix_type, 2)
        self.assertEqual(observation.satellites_visible, 0)

    def test_gps_recovery_requires_fix_type_at_least_three(self):
        connection = FakeConnection(
            {
                "GPS_RAW_INT": [
                    FakeMessage(fix_type=2, satellites_visible=10),
                    FakeMessage(fix_type=3, satellites_visible=10),
                ],
            }
        )

        observation = fault_injection.wait_for_gps_recovery(connection, timeout_seconds=1.0)

        self.assertEqual(observation.fix_type, 3)
        self.assertEqual(observation.satellites_visible, 10)

    def test_gps_recovery_requires_satellites_visible_greater_than_zero(self):
        connection = FakeConnection(
            {
                "GPS_RAW_INT": [
                    FakeMessage(fix_type=3, satellites_visible=0),
                    FakeMessage(fix_type=4, satellites_visible=8),
                ],
            }
        )

        observation = fault_injection.wait_for_gps_recovery(connection, timeout_seconds=1.0)

        self.assertEqual(observation.fix_type, 4)
        self.assertEqual(observation.satellites_visible, 8)

    def test_gps_loss_timeout_is_bounded(self):
        connection = FakeConnection(
            {
                "GPS_RAW_INT": [
                    FakeMessage(fix_type=3, satellites_visible=10),
                ],
            }
        )

        with self.assertRaisesRegex(fault_injection.GpsTelemetryTimeoutError, "GPS loss"):
            fault_injection.wait_for_gps_loss(connection, timeout_seconds=0.1)

    def test_gps_recovery_timeout_is_bounded(self):
        connection = FakeConnection(
            {
                "GPS_RAW_INT": [
                    FakeMessage(fix_type=3, satellites_visible=0),
                ],
            }
        )

        with self.assertRaisesRegex(
            fault_injection.GpsTelemetryTimeoutError,
            "GPS recovery",
        ):
            fault_injection.wait_for_gps_recovery(connection, timeout_seconds=0.1)

    def test_zero_or_negative_outage_duration_rejected(self):
        for duration_seconds in (0, -1):
            with self.subTest(duration_seconds=duration_seconds):
                with self.assertRaisesRegex(ValueError, "duration_seconds"):
                    fault_injection.inject_gps_outage(object(), duration_seconds)

    def test_outage_reads_sim_gps1_fix_type_before_modification(self):
        fake_time = FakeTime()
        connection = FakeConnection(
            {
                "PARAM_VALUE": [
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=6.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=1.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=6.0),
                ],
                "GPS_RAW_INT": [
                    FakeMessage(fix_type=1, satellites_visible=10),
                    FakeMessage(fix_type=6, satellites_visible=10),
                ],
            }
        )

        fault_injection.inject_gps_outage(
            connection,
            duration_seconds=1.0,
            timeout_seconds=1.0,
            time_provider=fake_time,
            sleeper=fake_time.sleep,
        )

        self.assertLess(
            connection.operations.index(
                ("param_request_read", b"SIM_GPS1_FIXTYPE", -1)
            ),
            connection.operations.index(
                (
                    "param_set",
                    b"SIM_GPS1_FIXTYPE",
                    1.0,
                    fault_injection.MAV_PARAM_TYPE_REAL32,
                )
            ),
        )

    def test_outage_disables_gps_before_waiting_for_loss(self):
        fake_time = FakeTime()
        connection = FakeConnection(
            {
                "PARAM_VALUE": [
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=6.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=1.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=6.0),
                ],
                "GPS_RAW_INT": [
                    FakeMessage(fix_type=1, satellites_visible=10),
                    FakeMessage(fix_type=6, satellites_visible=10),
                ],
            }
        )

        fault_injection.inject_gps_outage(
            connection,
            duration_seconds=1.0,
            timeout_seconds=1.0,
            time_provider=fake_time,
            sleeper=fake_time.sleep,
        )

        self.assertLess(
            connection.operations.index(
                (
                    "param_set",
                    b"SIM_GPS1_FIXTYPE",
                    1.0,
                    fault_injection.MAV_PARAM_TYPE_REAL32,
                )
            ),
            connection.operations.index(("recv_match", "GPS_RAW_INT")),
        )

    def test_outage_restores_gps_after_requested_duration(self):
        fake_time = FakeTime()
        connection = FakeConnection(
            {
                "PARAM_VALUE": [
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=6.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=1.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=6.0),
                ],
                "GPS_RAW_INT": [
                    FakeMessage(fix_type=1, satellites_visible=10),
                    FakeMessage(fix_type=6, satellites_visible=10),
                ],
            }
        )

        result = fault_injection.inject_gps_outage(
            connection,
            duration_seconds=5.0,
            timeout_seconds=1.0,
            time_provider=fake_time,
            sleeper=fake_time.sleep,
        )

        self.assertEqual(
            [call["param_value"] for call in connection.mav.param_set_calls],
            [1.0, 6.0],
        )
        self.assertTrue(result.gps_restored)
        self.assertEqual(result.original_fix_type_parameter, 6.0)
        self.assertEqual(result.injected_fix_type_parameter, 1.0)
        self.assertEqual(result.restored_fix_type_parameter, 6.0)
        self.assertEqual(result.actual_outage_duration_seconds, 5.0)

    def test_restore_uses_original_captured_value_not_hard_coded_six(self):
        fake_time = FakeTime()
        connection = FakeConnection(
            {
                "PARAM_VALUE": [
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=4.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=1.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=4.0),
                ],
                "GPS_RAW_INT": [
                    FakeMessage(fix_type=1, satellites_visible=10),
                    FakeMessage(fix_type=4, satellites_visible=8),
                ],
            }
        )

        result = fault_injection.inject_gps_outage(
            connection,
            duration_seconds=1.0,
            timeout_seconds=1.0,
            time_provider=fake_time,
            sleeper=fake_time.sleep,
        )

        self.assertEqual(
            [call["param_value"] for call in connection.mav.param_set_calls],
            [1.0, 4.0],
        )
        self.assertEqual(result.restored_fix_type_parameter, 4.0)

    def test_try_finally_restoration_occurs_when_exception_happens_during_outage(self):
        connection = FakeConnection(
            {
                "PARAM_VALUE": [
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=5.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=1.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=5.0),
                ],
            }
        )
        original_wait_for_gps_loss = fault_injection.wait_for_gps_loss

        def fail_wait_for_gps_loss(*args, **kwargs):
            raise RuntimeError("forced failure")

        try:
            fault_injection.wait_for_gps_loss = fail_wait_for_gps_loss
            with self.assertRaisesRegex(RuntimeError, "forced failure"):
                fault_injection.inject_gps_outage(
                    connection,
                    duration_seconds=1.0,
                    timeout_seconds=1.0,
                    sleeper=lambda duration: None,
                )
        finally:
            fault_injection.wait_for_gps_loss = original_wait_for_gps_loss

        self.assertEqual(
            [call["param_value"] for call in connection.mav.param_set_calls],
            [1.0, 5.0],
        )

    def test_gps_is_restored_even_if_recovery_verification_later_fails(self):
        fake_time = FakeTime()
        connection = FakeConnection(
            {
                "PARAM_VALUE": [
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=4.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=1.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=4.0),
                ],
                "GPS_RAW_INT": [
                    FakeMessage(fix_type=1, satellites_visible=10),
                ],
            }
        )

        with self.assertRaisesRegex(
            fault_injection.GpsTelemetryTimeoutError,
            "GPS recovery",
        ):
            fault_injection.inject_gps_outage(
                connection,
                duration_seconds=1.0,
                timeout_seconds=1.0,
                time_provider=fake_time,
                sleeper=fake_time.sleep,
            )

        self.assertEqual(
            [call["param_value"] for call in connection.mav.param_set_calls],
            [1.0, 4.0],
        )

    def test_repeated_gps_outage_runs_exact_count_and_preserves_events(self):
        fake_time = FakeTime()
        connection = FakeConnection(
            {
                "PARAM_VALUE": [
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=6.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=1.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=6.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=6.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=1.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=6.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=6.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=1.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=6.0),
                ],
                "GPS_RAW_INT": [
                    FakeMessage(fix_type=1, satellites_visible=0),
                    FakeMessage(fix_type=6, satellites_visible=10),
                    FakeMessage(fix_type=1, satellites_visible=0),
                    FakeMessage(fix_type=6, satellites_visible=10),
                    FakeMessage(fix_type=1, satellites_visible=0),
                    FakeMessage(fix_type=6, satellites_visible=10),
                ],
            }
        )

        result = fault_injection.inject_repeated_gps_outage(
            connection,
            duration_seconds=5.0,
            count=3,
            recovery_interval_seconds=30.0,
            timeout_seconds=1.0,
            time_provider=fake_time,
            sleeper=fake_time.sleep,
        )

        self.assertEqual(3, result.requested_count)
        self.assertEqual(3, result.completed_count)
        self.assertEqual(3, len(result.events))
        self.assertEqual([5.0, 5.0, 5.0], [event.requested_duration_seconds for event in result.events])
        self.assertEqual([1.0, 6.0, 1.0, 6.0, 1.0, 6.0], [call["param_value"] for call in connection.mav.param_set_calls])
        self.assertEqual(175.0, fake_time.now)

    def test_repeated_gps_outage_rejects_invalid_count_and_interval(self):
        with self.assertRaisesRegex(ValueError, "count"):
            fault_injection.inject_repeated_gps_outage(object(), 5.0, 0, 1.0)

        with self.assertRaisesRegex(ValueError, "recovery_interval_seconds"):
            fault_injection.inject_repeated_gps_outage(object(), 5.0, 1, -0.1)

    def test_repeated_gps_outage_stops_after_event_failure(self):
        calls = []
        original = fault_injection.inject_gps_outage

        def fake_inject(*args, **kwargs):
            calls.append(len(calls) + 1)
            if len(calls) == 2:
                raise RuntimeError("event 2 failed")
            return fault_injection.GpsOutageResult(
                requested_duration_seconds=5.0,
                original_fix_type_parameter=6.0,
                injected_fix_type_parameter=1.0,
                restored_fix_type_parameter=6.0,
                observed_loss_fix_type=1,
                observed_loss_satellites=0,
                recovered_fix_type=6,
                recovered_satellites=10,
                gps_restored=True,
                actual_outage_duration_seconds=5.0,
            )

        try:
            fault_injection.inject_gps_outage = fake_inject
            with self.assertRaisesRegex(RuntimeError, "event 2 failed"):
                fault_injection.inject_repeated_gps_outage(
                    object(),
                    duration_seconds=5.0,
                    count=3,
                    recovery_interval_seconds=0.0,
                )
        finally:
            fault_injection.inject_gps_outage = original

        self.assertEqual([1, 2], calls)

    def test_degraded_gps_recovery_runs_loss_degraded_and_final_recovery(self):
        fake_time = FakeTime()
        connection = FakeConnection(
            {
                "PARAM_VALUE": [
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=6.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=1.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=2.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=6.0),
                ],
                "GPS_RAW_INT": [
                    FakeMessage(fix_type=1, satellites_visible=0),
                    FakeMessage(fix_type=2, satellites_visible=4),
                    FakeMessage(fix_type=6, satellites_visible=10),
                ],
            }
        )

        result = fault_injection.inject_degraded_gps_recovery(
            connection,
            duration_seconds=5.0,
            degraded_fix_type=2,
            degraded_duration_seconds=5.0,
            timeout_seconds=1.0,
            time_provider=fake_time,
            sleeper=fake_time.sleep,
        )

        self.assertEqual([1.0, 2.0, 6.0], [call["param_value"] for call in connection.mav.param_set_calls])
        self.assertEqual(1, result.loss_observation.fix_type)
        self.assertEqual(2, result.degraded_observation.fix_type)
        self.assertEqual(6, result.final_recovery_observation.fix_type)
        self.assertEqual(5.0, result.actual_loss_duration_seconds)
        self.assertEqual(5.0, result.actual_degraded_duration_seconds)
        self.assertTrue(result.gps_restored)

    def test_degraded_gps_recovery_rejects_untrusted_fix_type_and_duration(self):
        with self.assertRaisesRegex(ValueError, "degraded_fix_type"):
            fault_injection.inject_degraded_gps_recovery(object(), 5.0, 3, 5.0)

        with self.assertRaisesRegex(ValueError, "degraded_duration_seconds"):
            fault_injection.inject_degraded_gps_recovery(object(), 5.0, 2, 0.0)

    def test_degraded_gps_recovery_restores_original_on_degraded_stage_failure(self):
        connection = FakeConnection(
            {
                "PARAM_VALUE": [
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=6.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=1.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=2.0),
                    FakeMessage(param_id="SIM_GPS1_FIXTYPE", param_value=6.0),
                ],
                "GPS_RAW_INT": [
                    FakeMessage(fix_type=1, satellites_visible=0),
                ],
            }
        )

        with self.assertRaisesRegex(
            fault_injection.GpsTelemetryTimeoutError,
            "Degraded GPS recovery",
        ):
            fault_injection.inject_degraded_gps_recovery(
                connection,
                duration_seconds=1.0,
                degraded_fix_type=2,
                degraded_duration_seconds=1.0,
                timeout_seconds=1.0,
                sleeper=lambda duration: None,
            )

        self.assertEqual([1.0, 2.0, 6.0], [call["param_value"] for call in connection.mav.param_set_calls])


if __name__ == "__main__":
    unittest.main()
