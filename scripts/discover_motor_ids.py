#!/usr/bin/env python3
"""Discover nonstandard Feetech IDs using PING and model-number READ only.

No broadcast, register writes, torque changes, reset, or motion instructions.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone

import scservo_sdk as sdk

from read_arm_state import ReadOnlyPort, SUPPORTED_BAUDRATES


def validate_probe_packet(packet):
    data = bytes(packet)
    if len(data) < 6 or data[:2] != b"\xff\xff" or data[2] not in range(253):
        raise ValueError("Discovery requires an individual ID from 0 through 252")
    if len(data) != data[3] + 4 or sum(data[2:]) & 255 != 255:
        raise ValueError("Invalid length or checksum")
    if len(data) == 6 and data[4] == 1:
        return data
    if len(data) == 8 and data[4:7] == bytes((2, 3, 2)):
        return data
    raise ValueError("Discovery only permits PING and READ model number")


class DiscoveryPort(ReadOnlyPort):
    def setPacketTimeout(self, packet_length):
        self.packet_start_time = self.getCurrentTime()
        self.packet_timeout = self.tx_time_per_byte * (packet_length + 3) + 60

    def writePort(self, packet):
        data = validate_probe_packet(packet)
        self.packet_counts["ping" if data[4] == 1 else "read"] += 1
        return self.ser.write(data)


def scan(path, baudrates, *, sdk_control_lines=False):
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "port": path,
        "mode": "ping_and_model_read_only",
        "host_dtr": sdk_control_lines,
        "host_rts": sdk_control_lines,
        "id_range": [0, 252],
        "results": [],
    }
    packet = sdk.PacketHandler(0)
    for baudrate in baudrates:
        port = DiscoveryPort(path, sdk_control_lines=sdk_control_lines)
        port.baudrate = baudrate
        result = {"baudrate": baudrate, "devices": [], "communication_results": {}}
        report["results"].append(result)
        try:
            port.openPort()
            time.sleep(0.15)
            for motor_id in range(253):
                previous_received_bytes = port.received_bytes
                model, code, error = packet.ping(port, motor_id)
                counts = result["communication_results"]
                counts[str(code)] = counts.get(str(code), 0) + 1
                if code == sdk.COMM_SUCCESS:
                    result["devices"].append({"id": motor_id, "model_number": model, "device_error": error})
                if port.received_bytes > previous_received_bytes and code != sdk.COMM_SUCCESS:
                    # Unexpected traffic may be a different protocol. Preserve it and stop.
                    result["stopped_on_unrecognized_data"] = True
                    break
        except Exception as error:
            result["fatal_error"] = f"{type(error).__name__}: {error}"
        finally:
            if port.ser is not None and port.ser.is_open:
                port.closePort()
            result["received_bytes"] = port.received_bytes
            result["received_prefix_hex"] = port.received_prefix.hex()
            result["transmitted_packets"] = port.packet_counts
            result["port_closed"] = port.ser is None or not port.ser.is_open
        print(f"{baudrate} baud: devices={result['devices']}, received={port.received_bytes} bytes", file=sys.stderr, flush=True)
        if result["devices"] or port.received_bytes or "fatal_error" in result:
            break
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--baudrates", type=int, nargs="+", choices=SUPPORTED_BAUDRATES, default=SUPPORTED_BAUDRATES)
    parser.add_argument(
        "--waveshare-a-sdk-lines", action="store_true",
        help="Use SDK-default DTR/RTS=True only for an identified Bus Servo Adapter (A)",
    )
    args = parser.parse_args()
    report = scan(args.port, args.baudrates, sdk_control_lines=args.waveshare_a_sdk_lines)
    print(json.dumps(report, indent=2))
    return 0 if any(r["devices"] for r in report["results"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
