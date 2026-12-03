"""Offline SDK/packet checks; these tests do not open any hardware port."""

import sys
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import scservo_sdk as sdk
from discover_motor_ids import DiscoveryPort, scan, validate_probe_packet
from read_arm_state import ReadOnlyPort


def packet(instruction, params=(), motor_id=1):
    data = [255, 255, motor_id, len(params) + 2, instruction, *params]
    return bytes([*data, (~sum(data[2:])) & 255])


class FakeMotorSerial:
    def __init__(self, motor_id=1):
        self.motor_id = motor_id
        self.received = bytearray()
        self.sent = []

    def flush(self):
        pass

    def write(self, data):
        self.sent.append(data)
        self.received.extend(packet(0, () if data[4] == 1 else (9, 3), self.motor_id))
        return len(data)

    def read(self, length):
        data = bytes(self.received[:length])
        del self.received[:length]
        return data


class ProtocolTests(unittest.TestCase):
    def test_scan_forwards_serial_profile_and_closes_port(self):
        for sdk_lines in (False, True):
            with patch("discover_motor_ids.DiscoveryPort") as port_type, \
                 patch("discover_motor_ids.sdk.PacketHandler") as packet_type, \
                 patch("discover_motor_ids.time.sleep"):
                port = port_type.return_value
                port.received_bytes = 0
                port.received_prefix = bytearray()
                port.packet_counts = {"ping": 0, "read": 0}
                port.ser.is_open = True
                port.closePort.side_effect = lambda: setattr(port.ser, "is_open", False)
                packet_type.return_value.ping.return_value = (0, -6, 0)
                report = scan("unused", [1000000], sdk_control_lines=sdk_lines)
                port_type.assert_called_once_with("unused", sdk_control_lines=sdk_lines)
                self.assertEqual(packet_type.return_value.ping.call_count, 253)
                self.assertEqual(report["host_dtr"], sdk_lines)
                self.assertEqual(report["host_rts"], sdk_lines)
                self.assertTrue(report["results"][0]["port_closed"])
                port.closePort.assert_called_once()

    def test_actual_sdk_ping_bytes_and_response_parser(self):
        port = ReadOnlyPort("unused")
        port.ser = FakeMotorSerial()
        port.tx_time_per_byte = 0.01
        model, result, error = sdk.PacketHandler(0).ping(port, 1)
        self.assertEqual((model, result, error), (777, 0, 0))
        self.assertEqual(port.ser.sent, [bytes.fromhex("ffff010201fb"), bytes.fromhex("ffff0104020302f3")])
        self.assertEqual(port.received_bytes, 14)

    def test_discovery_all_ids_accept_only_ping_model_read(self):
        for motor_id in range(253):
            validate_probe_packet(packet(1, motor_id=motor_id))
            validate_probe_packet(packet(2, (3, 2), motor_id))
        for motor_id in (253, 254, 255):
            with self.assertRaises(ValueError):
                validate_probe_packet(packet(1, motor_id=motor_id))

    def test_discovery_blocks_every_other_instruction(self):
        for instruction in set(range(256)) - {1, 2}:
            with self.assertRaises(ValueError):
                validate_probe_packet(packet(instruction, (40, 1)))
        for params in ((40, 1), (56, 2), (3, 3)):
            with self.assertRaises(ValueError):
                validate_probe_packet(packet(2, params))

    def test_discovery_sdk_handles_nonstandard_id(self):
        port = DiscoveryPort("unused")
        port.ser = FakeMotorSerial(42)
        port.tx_time_per_byte = 0.01
        self.assertEqual(sdk.PacketHandler(0).ping(port, 42), (777, 0, 0))


if __name__ == "__main__":
    unittest.main()
