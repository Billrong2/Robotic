import unittest

import cv2
import numpy as np

from cup_result import assess_cup_result, cup_contains_ball


class CupResultTests(unittest.TestCase):
    def setUp(self):
        self.rim = ((120., 100.), (160., 90.), 0.)
        self.empty = np.full((200, 260, 3), (150, 160, 180), np.uint8)

    def ball_at(self, xy):
        frame = self.empty.copy()
        cv2.circle(frame, xy, 19, (20, 145, 255), -1)
        return frame

    def test_new_ball_in_target_opening(self):
        self.assertTrue(assess_cup_result(self.empty, self.ball_at((125, 90)), self.rim))

    def test_ball_already_in_cup(self):
        full = self.ball_at((120, 100))
        self.assertFalse(assess_cup_result(full, full, self.rim))

    def test_ball_overlapping_the_outside_of_the_rim(self):
        self.assertFalse(cup_contains_ball(self.ball_at((120, 56)), self.rim))

    def test_ball_beside_cup_and_empty_cup(self):
        for frame in (self.empty, self.ball_at((235, 100))):
            self.assertFalse(cup_contains_ball(frame, self.rim))
