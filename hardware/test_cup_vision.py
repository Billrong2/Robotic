"""Offline red-cup and distractor scenes for the wrist camera."""

import unittest

import cv2
import numpy as np

from cup_vision import detect_red_white_cups


RED = (28, 25, 185)
WHITE = (225, 230, 228)


def draw_cup(image, cx, cy, rim_height):
    body = np.array([(cx - 50, cy), (cx + 50, cy), (cx + 32, cy + 84), (cx - 32, cy + 84)])
    cv2.fillConvexPoly(image, body, RED)
    cv2.ellipse(image, (cx, cy), (50, rim_height + 4), 0, 0, 360, RED, -1)
    cv2.ellipse(image, (cx, cy), (44, rim_height), 0, 0, 360, WHITE, -1)


class CupVisionTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((240, 360, 3), 162, dtype=np.uint8)

    def test_visible_rim_has_measured_center_and_boundary(self):
        draw_cup(self.image, 160, 80, 22)
        found, = detect_red_white_cups(self.image)
        self.assertEqual(found.kind, 'rim')
        np.testing.assert_allclose(found.center, (160, 80), atol=2)
        np.testing.assert_allclose(sorted(found.rim_ellipse[1]), (44, 88), atol=3)

    def test_side_view_gives_body_only(self):
        draw_cup(self.image, 160, 80, 6)
        found, = detect_red_white_cups(self.image)
        self.assertEqual(found.kind, 'body')
        self.assertIsNone(found.rim_ellipse)

    def test_clipped_rim_gives_body_only(self):
        draw_cup(self.image, 13, 80, 22)
        found, = detect_red_white_cups(self.image)
        self.assertEqual(found.kind, 'body')
        self.assertIsNone(found.rim_ellipse)

    def test_orange_ball_red_cable_and_plain_red_object(self):
        self.image[:] = WHITE
        cv2.circle(self.image, (75, 100), 30, (0, 135, 235), -1)
        cv2.rectangle(self.image, (175, 60), (235, 145), RED, -1)
        cv2.polylines(self.image, [np.array([(20, 186), (89, 198), (143, 168), (241, 197)])], False, RED, 4)
        self.assertEqual(detect_red_white_cups(self.image), [])

    def test_verified_rim_ranks_ahead_of_side_view(self):
        draw_cup(self.image, 80, 80, 5)
        draw_cup(self.image, 260, 80, 23)
        self.assertEqual([c.kind for c in detect_red_white_cups(self.image)], ['rim', 'body'])

    def test_inverted_cup_with_white_lip_and_shadowed_interior(self):
        # The pale mouth extends past the red sidewall and its lower half is against the table.
        for lining in ((148, 145, 182), (105, 111, 131)):
            with self.subTest(lining=lining):
                self.image[:] = (143, 150, 142)
                body = np.array([(135, 23), (183, 23), (204, 127), (115, 127)])
                cv2.fillConvexPoly(self.image, body, RED)
                cv2.ellipse(self.image, (160, 129), (54, 29), 5, 0, 360, WHITE, -1)
                cv2.ellipse(self.image, (160, 129), (51, 26), 5, 0, 360, lining, -1)
                found, = detect_red_white_cups(self.image)
                self.assertEqual(found.kind, 'rim')
                np.testing.assert_allclose(found.center, (160, 129), atol=3)


if __name__ == '__main__':
    unittest.main()
