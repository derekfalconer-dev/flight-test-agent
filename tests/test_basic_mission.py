
"""Unit tests for safe MAVLink heartbeat connection behavior."""

from __future__ import annotations

import importlib
import unittest


connect_module = importlib.import_module("src.connect")


class FakeMavlinkModule:
    """Small fake pymavlink mavutil module for deterministic tests."""

    def __init__(self, connection):
        self.connection = connection
        self.connection_strings = []

    def mavlink_connection(self, connection_string):
        self.connection_strings.append(connection_string)
        return self.connection


class FakeConnection:
    """Small fake MAVLink connection with controllable heartbeat behavior."""

    def __init__(self, heartbeat):
        self.heartbeat = heartbeat
        self.target_system = 1
        self.target_component = 1
        self.wait_heartbeat_timeouts = []

    def wait_heartbeat(self, timeout):
        self.wait_heartbeat_timeouts.append(timeout)
        return self.heartbeat


class ConnectToMavlinkTests(unittest.TestCase):
    def test_successful_heartbeat_returns_metadata(self):
        fake_connection = FakeConnection(heartbeat=object())
        fake_mavutil = FakeMavlinkModule(fake_connection)

        metadata = connect_module.connect_to_mavlink(
            "tcp:127.0.0.1:5770",
            timeout_seconds=2.5,
            mavutil_module=fake_mavutil,
        )

        self.assertEqual(metadata.connection_string, "tcp:127.0.0.1:5770")
        self.assertEqual(metadata.target_system, 1)
        self.assertEqual(metadata.target_component, 1)
        self.assertEqual(fake_mavutil.connection_strings, ["tcp:127.0.0.1:5770"])
        self.assertEqual(fake_connection.wait_heartbeat_timeouts, [2.5])

    def test_timeout_raises_clear_exception(self):
        fake_connection = FakeConnection(heartbeat=None)
        fake_mavutil = FakeMavlinkModule(fake_connection)

        with self.assertRaisesRegex(
            connect_module.HeartbeatTimeoutError,
            "No MAVLink heartbeat received",
        ):
            connect_module.connect_to_mavlink(
                "tcp:127.0.0.1:5770",
                timeout_seconds=0.1,
                mavutil_module=fake_mavutil,
            )

        self.assertEqual(fake_mavutil.connection_strings, ["tcp:127.0.0.1:5770"])
        self.assertEqual(fake_connection.wait_heartbeat_timeouts, [0.1])


if __name__ == "__main__":
    unittest.main()
