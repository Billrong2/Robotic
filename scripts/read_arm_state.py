#!/usr/bin/env python3
"""Read raw SO101-candidate motor state; reject all servo write instructions.

Register definitions:
https://github.com/huggingface/lerobot/blob/main/src/lerobot/motors/feetech/tables.py
This is not calibration and provides no motion-control interface.
"""

import argparse
import json
import time
from datetime import datetime, timezone

import scservo_sdk as sdk
import serial


REGISTERS = {
    "firmware_major": (0, 1),
    "firmware_minor": (1, 1),
    "motor_id": (5, 1),
    "baud_code": (6, 1),
    "min_position_limit_raw": (9, 2),
    "max_position_limit_raw": (11, 2),
    "homing_offset_raw": (31, 2),
    "operating_mode": (33, 1),
    "torque_enabled": (40, 1),
    "position_raw": (56, 2),
    "voltage_raw": (62, 1),
    "temperature_c": (63, 1),
    "status": (65, 1),
    "moving": (66, 1),
}
ALLOWED_READS = frozenset(REGISTERS.values()) | {(3, 2)}
SUPPORTED_BAUDRATES = (1000000, 500000, 250000, 128000, 115200, 57600, 38400, 19200)
EXPECTED_LABELS = (
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
)


def validate_packet(packet):
    """Allow only individually addressed PING and whitelisted READ packets."""
    data = bytes(packet)
    if len(data) < 6 or data[:2] != b"\xff\xff":
        raise ValueError("Invalid packet header or size")
    if data[2] not in range(1, 7):
        raise ValueError("Only IDs 1 through 6 are allowed; no broadcast")
    if len(data) != data[3] + 4 or sum(data[2:]) & 0xFF != 0xFF:
        raise ValueError("Invalid packet length or checksum")
    if data[4] == 1 and len(data) == 6:
        return data
    if data[4] == 2 and len(data) == 8 and (data[5], data[6]) in ALLOWED_READS:
        return data
    raise ValueError("Blocked: only PING and approved READ instructions are allowed")


class ReadOnlyPort(sdk.PortHandler):
    def __init__(self, path, *, sdk_control_lines=False):
        super().__init__(path)
        self.sdk_control_lines = sdk_control_lines
        self.packet_counts = {"ping": 0, "read": 0}
        self.received_bytes = 0
        self.received_prefix = bytearray()

    def setupPort(self, cflag_baud):
        if self.is_open:
            raise RuntimeError("Refusing to reopen an active port")
        self.ser = serial.Serial(
            port=None, baudrate=self.baudrate, bytesize=serial.EIGHTBITS,
            timeout=0, write_timeout=1, exclusive=True,
        )
        # Stock SDK defaults are tested only on the visually identified direct
        # Waveshare Bus Servo Adapter (A), not an ESP32/reset-controlled board.
        self.ser.dtr = self.sdk_control_lines
        self.ser.rts = self.sdk_control_lines
        self.ser.port = self.port_name
        self.ser.open()
        self.is_open = True
        self.ser.reset_input_buffer()
        self.tx_time_per_byte = 10000.0 / self.baudrate
        return True

    def getCurrentTime(self):
        return time.monotonic() * 1000

    def setPacketTimeout(self, packet_length):
        self.packet_start_time = self.getCurrentTime()
        self.packet_timeout = self.tx_time_per_byte * (packet_length + 3) + 250

    def writePort(self, packet):
        data = validate_packet(packet)
        self.packet_counts["ping" if data[4] == 1 else "read"] += 1
        return self.ser.write(data)

    def readPort(self, length):
        data = super().readPort(length)
        self.received_bytes += len(data)
        self.received_prefix.extend(data[:max(0, 128 - len(self.received_prefix))])
        return data


def diagnose(path, baudrate=1000000, *, sdk_control_lines=False):
    if baudrate not in SUPPORTED_BAUDRATES:
        raise ValueError("Unsupported host baud rate")
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "port": path,
        "baudrate": baudrate,
        "mode": "read_only_no_torque_or_configuration_changes",
        "host_dtr": sdk_control_lines,
        "host_rts": sdk_control_lines,
        "calibration_verified": False,
        "joint_name_mapping_verified": False,
        "motors": [],
    }
    port = ReadOnlyPort(path, sdk_control_lines=sdk_control_lines)
    port.baudrate = baudrate
    packet = sdk.PacketHandler(0)
    try:
        if not port.openPort():
            raise RuntimeError("Could not open serial port")
        time.sleep(0.15)
        for motor_id, expected_label in enumerate(EXPECTED_LABELS, 1):
            motor = {"id": motor_id, "expected_joint_unverified": expected_label}
            report["motors"].append(motor)
            model, result, error = packet.ping(port, motor_id)
            motor.update(model_number=model, communication_result=result, device_error=error)
            if result != sdk.COMM_SUCCESS:
                motor["communication_message"] = packet.getTxRxResult(result)
                continue
            if model != 777:
                motor["note"] = "Unexpected model; no model-specific registers read"
                continue
            readings = motor["registers"] = {}
            for name, (address, size) in REGISTERS.items():
                method = packet.read1ByteTxRx if size == 1 else packet.read2ByteTxRx
                value, result, error = method(port, motor_id, address)
                readings[name] = {"raw": value, "communication_result": result, "device_error": error}
                if result != sdk.COMM_SUCCESS:
                    motor["note"] = "Read failed; remaining reads for this motor skipped"
                    break
    except Exception as error:
        report["fatal_error"] = f"{type(error).__name__}: {error}"
    finally:
        if port.ser is not None and port.ser.is_open:
            port.closePort()
        report["transmitted_packets"] = port.packet_counts
        report["received_bytes"] = port.received_bytes
        report["received_prefix_hex"] = port.received_prefix.hex()
        report["port_closed"] = port.ser is None or not port.ser.is_open
        report["all_expected_motors_responded"] = len(report["motors"]) == 6 and all(
            motor.get("communication_result") == sdk.COMM_SUCCESS
            and motor.get("model_number") == 777
            for motor in report["motors"]
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--baudrate", type=int, choices=SUPPORTED_BAUDRATES, default=1000000)
    parser.add_argument(
        "--waveshare-a-sdk-lines", action="store_true",
        help="Use SDK-default DTR/RTS=True only for an identified Bus Servo Adapter (A)",
    )
    args = parser.parse_args()
    report = diagnose(args.port, args.baudrate, sdk_control_lines=args.waveshare_a_sdk_lines)
    print(json.dumps(report, indent=2))
    if "fatal_error" in report:
        return 1
    return 0 if report["all_expected_motors_responded"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
