"""Regress the camera registration and the exact motor goals of the successful trial."""

import hashlib
import unittest

import numpy as np

import sim_deploy as sd
from station_adjust import adjust_cup_recordings
from station_profile import load_profile, load_recordings


class StationProfileTests(unittest.TestCase):
    def test_motor_goals_match_the_validated_trial(self):
        signatures = {
            "prepare": "57a6ec046da842fd1db24ced9daca1db94e100ef8b2356e469a8e7d0dc12aceb",
            "sweep": "417f5df654184c21989bd6fdf0895b90ff7ee7a9a10b87ffdeb83b1954bce56f",
            "return": "807df8dd4af923ae415a6e3493dddd8b161a9c5eba2b78b18cd210c6e45cbad1",
        }
        profile = load_profile()
        for phase, record in load_recordings(profile, "test", "test").items():
            with self.subTest(phase=phase):
                speed_limit = 32 if phase == "sweep" else 10
                plan = sd.tr.make_plan(record, 1, speed_limit, verbose=False)
                raw = np.array([[pose[j] for j in sd.JOINTS] for pose in plan["targets"]], dtype="<i2")
                self.assertEqual(hashlib.sha256(raw.tobytes()).hexdigest(), signatures[phase])

    def test_direct_views_recover_the_measured_pickup(self):
        profile = load_profile()
        search = sd.ball_from_view(
            profile["references"]["search"], [-0.29165046],
            [0.08211704, -0.22796313], [228.72154, 384.20031],
        )
        hover = sd.ball_from_view(
            profile["references"]["hover"], [-0.29234302],
            search, [226.64551, 328.64507],
        )
        np.testing.assert_allclose(hover, profile["pickup_xy_m"], atol=1e-7)
        self.assertLess(np.linalg.norm(hover - search), 0.004)

    def test_local_registration_preserves_gripper_timing_and_observation_pose(self):
        records = load_recordings(load_profile(), "test", "test")
        shifted, audit = adjust_cup_recordings(records, [-.008, -.012], uncertainty_m=.003)
        for name, rec in records.items():
            original = np.array(rec["positions"])
            adjusted = np.array(shifted[name]["positions"])
            np.testing.assert_array_equal(adjusted[:, 5], original[:, 5])
            self.assertEqual(rec["t"], shifted[name]["t"])
            self.assertGreater(audit["clearance"][name]["rim_m"], .03)
            if name == "sweep":
                np.testing.assert_array_equal(np.diff(adjusted, axis=0), np.diff(original, axis=0))
                self.assertFalse(np.array_equal(original[0], adjusted[0]))
            else:
                at_observation = 0 if name == "prepare" else -1
                np.testing.assert_array_equal(original[at_observation], adjusted[at_observation])
        self.assertGreater(audit["minimum_margin_m"], 0.)
        with self.assertRaisesRegex(ValueError, "envelope"):
            adjust_cup_recordings(records, [.04, 0.])


if __name__ == "__main__":
    unittest.main()
