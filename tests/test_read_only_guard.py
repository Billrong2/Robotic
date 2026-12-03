import importlib.util
import unittest
from unittest.mock import patch
from pathlib import Path


spec = importlib.util.spec_from_file_location(
    "arm_state", Path(__file__).resolve().parents[1] / "scripts/read_arm_state.py"
)
arm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(arm)


def packet(instruction, params=(), motor_id=1):
    data = [255, 255, motor_id, len(params) + 2, instruction, *params]
    return bytes([*data, (~sum(data[2:])) & 255])


class GuardTests(unittest.TestCase):
    def test_control_lines_set_before_open_for_each_profile(self):
        for sdk_lines in (False, True):
            events = []

            class FakeSerial:
                def __init__(self, **kwargs):
                    self.options = kwargs

                def open(self):
                    events.append((self.dtr, self.rts, self.port))

                def reset_input_buffer(self):
                    pass

            port = arm.ReadOnlyPort("unused", sdk_control_lines=sdk_lines)
            with patch.object(arm.serial, "Serial", FakeSerial):
                self.assertTrue(port.setupPort(None))
            self.assertEqual(events, [(sdk_lines, sdk_lines, "unused")])
            self.assertEqual(port.packet_counts, {"ping": 0, "read": 0})

    def test_invalid_baud_rejected_before_open(self):
        with self.assertRaises(ValueError):
            arm.diagnose("must-not-open", baudrate=12345)

    def test_ping_allowed(self):
        for motor_id in range(1, 7):
            arm.validate_packet(packet(1, motor_id=motor_id))

    def test_only_listed_reads_allowed(self):
        for address, length in arm.ALLOWED_READS:
            arm.validate_packet(packet(2, (address, length)))
        with self.assertRaises(ValueError):
            arm.validate_packet(packet(2, (42, 2)))

    def test_all_other_instructions_rejected(self):
        for instruction in set(range(256)) - {1, 2}:
            with self.assertRaises(ValueError):
                arm.validate_packet(packet(instruction, (40, 1)))

    def test_no_broadcast_or_other_ids(self):
        for motor_id in set(range(256)) - set(range(1, 7)):
            with self.assertRaises(ValueError):
                arm.validate_packet(packet(1, motor_id=motor_id))

    def test_malformed_packets_rejected(self):
        for data in (b"", b"\xff", packet(1)[:-1], packet(1) + b"\x00", packet(1)[:-1] + b"\x00"):
            with self.assertRaises(ValueError):
                arm.validate_packet(data)

    def test_blocked_write_never_reaches_serial(self):
        class FakeSerial:
            def write(self, data):
                raise AssertionError("Must not reach serial")

        port = arm.ReadOnlyPort("unused")
        port.ser = FakeSerial()
        with self.assertRaises(ValueError):
            port.writePort(packet(3, (40, 1)))
        self.assertEqual(port.packet_counts, {"ping": 0, "read": 0})


if __name__ == "__main__":
    unittest.main()
