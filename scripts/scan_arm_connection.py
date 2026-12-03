#!/usr/bin/env python3
"""Check expected motor IDs at supported host baud rates, without servo writes."""

import argparse
import json
import sys

from read_arm_state import SUPPORTED_BAUDRATES, diagnose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument(
        "--waveshare-a-sdk-lines", action="store_true",
        help="Use SDK-default DTR/RTS=True only for an identified Bus Servo Adapter (A)",
    )
    args = parser.parse_args()
    reports = []
    for baudrate in SUPPORTED_BAUDRATES:
        report = diagnose(args.port, baudrate, sdk_control_lines=args.waveshare_a_sdk_lines)
        reports.append(report)
        replies = [m["id"] for m in report["motors"] if m.get("communication_result") == 0]
        print(f"Host baud {baudrate}: replies={replies}, received_bytes={report['received_bytes']}", file=sys.stderr)
        if "fatal_error" in report or replies:
            break
    print(json.dumps({"host_baud_scan_only": True, "reports": reports}, indent=2))
    return 0 if any(r["all_expected_motors_responded"] for r in reports) else 2


if __name__ == "__main__":
    raise SystemExit(main())
