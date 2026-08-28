"""Unit tests for read-only MAVLink telemetry snapshots."""

from __future__ import annotations

import importlib
import unittest


telemetry_module = importlib.import_module("src.telemetry")


class FakeMessage:
    """Simple MAVLink-like message with arbitrary attributes."""

    def __init__(self, **attributes):
        for name, value in attributes.items():
            setattr(self, name, value)


class FakeConnection:
    """Small fake pymavlink connection with deterministic recv_match behavior."""

    def __init__(self, messages_by_type, mode_mapping):
        self.messages_by_type = {
            message_type: list(messages)
            for message_type, messages in messages_by_type.items()
        }
        self._mode_mapping = mode_mapping
        self.recv_match_calls = []

    def recv_match(self, type, blocking, timeout):
        self.recv_match_calls.append(
            {
                "type": type,
                "blocking": blocking,
                "timeout": timeout,
            }
        )
        messages = self.messages_by_type.get(type, [])
        return messages.pop(0) if messages else None

    def mode_mapping(self):
        return self._mode_mapping


class ReadVehicleStateTests(unittest.TestCase):
    def test_reads_required_vehicle_state_fields(self):
        connection = FakeConnection(
            messages_by_type={
                "HEARTBEAT": [
                    FakeMessage(
                        base_mode=telemetry_module.MAV_MODE_FLAG_SAFETY_ARMED,
                        custom_mode=4,
                    )
                ],
                "GLOBAL_POSITION_INT": [FakeMessage(relative_alt=12345)],
                "GPS_RAW_INT": [FakeMessage(fix_type=6, satellites_visible=10)],
            },
            mode_mapping={
                "STABILIZE": 0,
                "AUTO": 3,
                "GUIDED": 4,
            },
        )

        state = telemetry_module.read_vehicle_state(connection, timeout_seconds=1.5)

        self.assertTrue(state.armed)
        self.assertEqual(state.mode, "GUIDED")
        self.assertEqual(state.relative_altitude_m, 12.345)
        self.assertEqual(state.gps_fix_type, 6)
        self.assertEqual(state.satellites_visible, 10)
        self.assertEqual(
            connection.recv_match_calls,
            [
                {"type": "HEARTBEAT", "blocking": True, "timeout": 1.5},
                {"type": "GLOBAL_POSITION_INT", "blocking": True, "timeout": 1.5},
                {"type": "GPS_RAW_INT", "blocking": True, "timeout": 1.5},
            ],
        )

    def test_decodes_disarmed_state_from_heartbeat_base_mode(self):
        connection = FakeConnection(
            messages_by_type={
                "HEARTBEAT": [FakeMessage(base_mode=0, custom_mode=0)],
                "GLOBAL_POSITION_INT": [FakeMessage(relative_alt=0)],
                "GPS_RAW_INT": [FakeMessage(fix_type=3, satellites_visible=7)],
            },
            mode_mapping={
                "STABILIZE": 0,
            },
        )

        state = telemetry_module.read_vehicle_state(connection, timeout_seconds=0.5)

        self.assertFalse(state.armed)
        self.assertEqual(state.mode, "STABILIZE")

    def test_converts_global_position_vz_to_positive_up_climb_rate(self):
        connection = FakeConnection(
            messages_by_type={
                "HEARTBEAT": [
                    FakeMessage(
                        base_mode=telemetry_module.MAV_MODE_FLAG_SAFETY_ARMED,
                        custom_mode=4,
                    )
                ],
                "GLOBAL_POSITION_INT": [
                    FakeMessage(relative_alt=1000, vz=-250, lat=473977420, lon=85455940)
                ],
                "GPS_RAW_INT": [FakeMessage(fix_type=3, satellites_visible=7)],
            },
            mode_mapping={"GUIDED": 4},
        )

        state = telemetry_module.read_vehicle_state(connection, timeout_seconds=0.5)

        self.assertEqual(2.5, state.climb_rate_mps)
        self.assertAlmostEqual(47.397742, state.latitude_deg)
        self.assertAlmostEqual(8.545594, state.longitude_deg)

    def test_positive_down_vz_converts_to_negative_climb_rate(self):
        connection = FakeConnection(
            messages_by_type={
                "HEARTBEAT": [FakeMessage(base_mode=0, custom_mode=0)],
                "GLOBAL_POSITION_INT": [FakeMessage(relative_alt=1000, vz=125)],
                "GPS_RAW_INT": [FakeMessage(fix_type=3, satellites_visible=7)],
            },
            mode_mapping={"STABILIZE": 0},
        )

        state = telemetry_module.read_vehicle_state(connection, timeout_seconds=0.5)

        self.assertEqual(-1.25, state.climb_rate_mps)

    def test_timeout_identifies_missing_required_message(self):
        connection = FakeConnection(
            messages_by_type={
                "HEARTBEAT": [FakeMessage(base_mode=0, custom_mode=0)],
                "GPS_RAW_INT": [FakeMessage(fix_type=3, satellites_visible=7)],
            },
            mode_mapping={
                "STABILIZE": 0,
            },
        )

        with self.assertRaisesRegex(
            telemetry_module.TelemetryTimeoutError,
            "GLOBAL_POSITION_INT",
        ):
            telemetry_module.read_vehicle_state(connection, timeout_seconds=0.1)


if __name__ == "__main__":
    unittest.main()
