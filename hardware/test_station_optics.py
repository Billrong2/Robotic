"""Offline measurements from the Group 9 cup station."""

import copy
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import station_optics as optics


class StationOpticsTests(unittest.TestCase):
    def setUp(self):
        fixture = Path(__file__).parent / "fixtures" / "group9_cup_station.json"
        profile = json.loads(fixture.read_text())
        self.before = {name: {"joints": profile["cup_view_joints"][name],
                              "ellipse": profile["cup_views"][name]} for name in ("cup", "carry")}
        self.after = {
            "cup": {"joints": dict(zip(optics.sd.ARM, [2042, 1206, 2511, 2505, 2045])),
                    "ellipse": ((465.829, 293.618), (163.420, 261.633), 92.869)},
            "carry": {"joints": dict(zip(optics.sd.ARM, [1874, 1198, 2514, 2507, 2045])),
                      "ellipse": ((199.102, 271.172), (156.424, 262.832), 104.542)},
        }

    def test_two_recorded_views_and_independent_return_to_survey(self):
        first = optics.estimate_station_shift(self.before, self.after)
        np.testing.assert_allclose(first["delta_xy_m"], [-0.0074, -0.0123], atol=0.0006)
        self.assertLess(first["uncertainty_m"], 0.006)
        self.after["cup"] = {
            "joints": dict(zip(optics.sd.ARM, [2044, 1198, 2518, 2507, 2045])),
            "ellipse": ((461.825, 297.818), (162.473, 261.612), 93.191),
        }
        repeat = optics.estimate_station_shift(self.before, self.after)
        self.assertLess(np.linalg.norm(np.subtract(first["delta_xy_m"], repeat["delta_xy_m"])), 0.002)

    def test_unchanged_station(self):
        result = optics.estimate_station_shift(self.before, self.before)
        np.testing.assert_allclose(result["delta_xy_m"], [0, 0], atol=1e-7)

    def test_duplicate_camera_viewpoint(self):
        views = {name: self.before["cup"] for name in ("cup", "carry")}
        with self.assertRaisesRegex(ValueError, "distinct"):
            optics.estimate_station_shift(views, views)

    def test_encoder_or_inconsistent_rim_rejected(self):
        changed = copy.deepcopy(self.after)
        changed["cup"]["joints"]["elbow_flex"] += 70
        with self.assertRaisesRegex(ValueError, "pose"):
            optics.estimate_station_shift(self.before, changed)
        self.after["carry"]["ellipse"] = self.before["carry"]["ellipse"]
        with self.assertRaises(ValueError):
            optics.estimate_station_shift(self.before, self.after)

    def test_missing_and_ambiguous_rims(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        rim = self.after["cup"]["ellipse"]
        hit = SimpleNamespace(kind="rim", rim_ellipse=rim)
        body = SimpleNamespace(kind="body", rim_ellipse=None)
        with patch.object(optics, "detect_red_white_cups", return_value=[body, hit]):
            self.assertEqual(optics.select_station_rim(frame, self.before["cup"]["ellipse"]), rim)
        for candidates in ([body], [hit, hit]):
            with self.subTest(count=len(candidates)), patch.object(
                    optics, "detect_red_white_cups", return_value=candidates):
                with self.assertRaises(ValueError):
                    optics.select_station_rim(frame, self.before["cup"]["ellipse"])


if __name__ == "__main__":
    unittest.main()
