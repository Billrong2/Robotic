"""Station control decisions using synthetic observations and the recorded cup geometry."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import cup_station as station
from station_profile import load_profile


class StationTests(unittest.TestCase):
    def setUp(self):
        self.profile = load_profile()
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.io = Mock()
        self.io.open_raw = 2810
        self.io.frames.side_effect = lambda tag, count: [self.frame] * count

    def test_station_search_rate_and_grasp_height_match_the_physical_trial(self):
        sd = station.sd
        args = SimpleNamespace(port="TEST", usb_serial="TEST", mapping=None, episode=sd.DEFAULT_EPISODE,
                               arm_source="q", max_arm_speed=90., pickup_speed=.21)
        with patch.object(sd, "capture", return_value={"calibration": self.profile["calibration"]}):
            io = station.Hardware(Mock(), Mock(), self.profile, args, Path("."))
        xy = self.profile["pickup_xy_m"]
        with patch.object(sd.tr, "replay") as replay, patch.object(sd, "IMAGE_SETTLE", 0), \
                patch.object(sd, "ball_held", return_value=True):
            io.view("search", xy)
            self.assertAlmostEqual(replay.call_args.kwargs["approach_rate"], 6.)
            self.assertTrue(io.grasp(xy))
            plan = replay.call_args.args[4]
        self.assertEqual(plan["speed"], .21)
        self.assertIsNone(plan["burst_load_limit"])
        grasp_q = sd.ik_down(np.r_[xy, sd.BALL_Z], sd.seed_towards(io.ctx.seeds["pick"], xy))
        closed_pose = sd.arm_to_raw(grasp_q, io.ctx.mapping) | {sd.GRIPPER: io.ctx.closed}
        self.assertIn(closed_pose, plan["targets"])

    def test_local_search_recovers_one_centimeter_offset(self):
        start = np.array(self.profile["pickup_seed_xy_m"])
        target = start + [0.011, 0.]
        positions = []

        def view(level, xy):
            positions.append((level, np.array(xy)))
            return np.zeros(5)

        def capture(tag, count):
            level, xy = positions[-1]
            if tag == "search_0":
                return [None] * count
            ref = self.profile["references"][level]
            polar = station.sd.to_polar(target - xy, 0.)
            center = np.asarray(ref["pixel"]) + ref["jacobian"] @ polar
            return [(*center, ref["radius_px"])] * count

        self.io.view.side_effect = view
        with patch.object(station.sd, "detect_ball", side_effect=lambda hit, *_: hit):
            result = station.lock_ball(self.io, self.profile, capture)
        np.testing.assert_allclose(result, target)
        self.assertEqual([level for level, _ in positions], ["search", "search", "hover"])

    def test_no_target_exhausts_only_five_search_views(self):
        self.io.view.return_value = np.zeros(5)
        with patch.object(station.sd, "detect_ball", return_value=None):
            with self.assertRaisesRegex(station.StationStop, "No stable"):
                station.lock_ball(self.io, self.profile, lambda _, n: [self.frame] * n)
        self.assertEqual(self.io.view.call_count, 5)

    def test_held_ball_requires_image_and_encoder_agreement(self):
        self.io.position.return_value = {"gripper": 2434}
        with self.assertRaises(station.StationStop):
            station.verify_grip(self.io, [self.frame] * 3, 2409)
        hsv = np.zeros_like(self.frame)
        hsv[:125, :350] = [12, 190, 200]
        held = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        station.verify_grip(self.io, [self.frame, held, held], 2409)
        self.io.position.return_value = {"gripper": 2750}
        with self.assertRaises(station.StationStop):
            station.verify_grip(self.io, [held] * 3, 2409)

    def test_occupied_cup_blocks_all_motor_commands(self):
        ref = self.profile["cup_views"]["cup"]
        ellipse = (ref["center_px"], ref["axes_px"], ref["angle_deg"])
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(station, "match_rim", return_value=ellipse), \
                 patch.object(station, "cup_contains_ball", return_value=True):
                with self.assertRaisesRegex(station.StationStop, "already"):
                    station.run_station(self.io, self.profile, directory)
            report = json.loads((Path(directory) / "result.json").read_text())
        self.io.move_pose.assert_not_called()
        self.io.segment.assert_not_called()
        self.assertFalse(report["release_confirmed"])

    def test_unverified_grasp_cannot_reach_throw_stage(self):
        self.io.grasp.return_value = False
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(station, "observe_cup", return_value=[(self.frame, None)]), \
                 patch.object(station, "lock_ball", return_value=np.array([.084, -.229])):
                with self.assertRaisesRegex(station.StationStop, "after lifting"):
                    station.run_station(self.io, self.profile, directory)
        self.io.segment.assert_not_called()

    def test_interrupted_run_directory_cannot_start_another_throw(self):
        with tempfile.TemporaryDirectory() as directory:
            station.reserve_output(directory)
            with self.assertRaises(FileExistsError):
                station.run_station(self.io, self.profile, directory)
        self.io.check_start.assert_not_called()

    def test_cup_is_rechecked_after_grasp_before_preparing_a_throw(self):
        self.io.grasp.return_value = True
        shifted_views = {"carry": {"center_px": [199., 271.]}, "cup": {"center_px": [466., 294.]}}
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(station, "lock_ball", return_value=np.array([.084, -.229])), \
                 patch.object(station, "verify_grip"), \
                 patch.object(station, "measure_moved_cup", return_value=(shifted_views, {})), \
                 patch.object(station, "observe_cup", side_effect=[station.CupViewMismatch(), station.CupViewMismatch()]) as observe:
                with self.assertRaises(station.CupViewMismatch):
                    station.run_station(self.io, self.profile, directory)
            self.assertEqual(observe.call_args.args[1], shifted_views["carry"])
        self.io.segment.assert_not_called()


if __name__ == "__main__":
    unittest.main()
