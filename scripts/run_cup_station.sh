#!/bin/bash
# Run the Group 9 station from the repository root.
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$project_dir"
source scripts/local_env.sh
if [[ -r local/station.env ]]; then source local/station.env; fi
python_bin="${STATION_PYTHON:-python}"
if [[ -z "${STATION_PYTHON:-}" ]]; then
    for candidate in .venv-arm/bin/python .conda/envs/so101-arm/bin/python .conda/envs/lerobot/bin/python; do
        if [[ -x "$candidate" ]]; then python_bin="$project_dir/$candidate"; break; fi
    done
fi
mode="${1:-run}"
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
    run|check)
        if [[ -n "${PORT:-}" ]]; then set -- --port "$PORT" "$@"; fi
        if [[ -n "${ARM_SERIAL:-}" ]]; then set -- --usb-serial "$ARM_SERIAL" "$@"; fi
        if [[ "$mode" == run ]]; then set -- --record-video "$@"; fi
        exec "$python_bin" -u hardware/cup_station.py "$mode" "$@"
        ;;
    replay)
        if [[ -n "${TRIAL_DIR:-}" ]]; then set -- --evidence "$TRIAL_DIR" "$@"; fi
        exec "$python_bin" -u hardware/cup_station.py replay "$@"
        ;;
    *)
        echo 'Usage: run_cup_station.sh [run|check|replay] [station options]' >&2
        exit 2
        ;;
esac
