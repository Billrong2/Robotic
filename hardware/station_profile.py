"""Load the Group 9 ping-pong station and the three recorded cup-side movements."""

import json
from pathlib import Path

import numpy as np


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def load_profile():
    return json.loads((FIXTURES / "group9_cup_station.json").read_text(encoding="utf-8"))


def load_recordings(profile, port, usb_serial):
    """Expand the original 60 Hz samples into the format consumed by teach_replay."""
    recordings = {}
    with np.load(FIXTURES / "group9_cup_trajectories.npz", allow_pickle=False) as samples:
        for phase in ("prepare", "sweep", "return"):
            positions = samples[phase]
            recordings[phase] = {
                "format": "so101-teach-v1",
                "source": "Group 9 near red cup, 2026-12-01",
                "segment": phase,
                "joints": profile["joints"],
                "calibration": profile["calibration"],
                "port": port,
                "usb_serial": usb_serial,
                "t": (np.arange(len(positions)) / 60).round(6).tolist(),
                "positions": positions.tolist(),
            }
    return recordings
