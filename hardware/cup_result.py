"""Identify an orange ping-pong ball seen through the opening of the station's red cup."""

import cv2
import numpy as np


def cup_contains_ball(frame, rim_ellipse):
    """Use the entire orange component to reject a ball partly crossing the rim from outside."""
    if rim_ellipse is None or frame is None:
        return False
    center, axes, angle = rim_ellipse
    diameter = max(axes)
    if min(axes) <= 0 or diameter < 20:
        return False
    opening = np.zeros(frame.shape[:2], np.uint8)
    cv2.ellipse(opening, (tuple(center), tuple(axes), angle), 255, -1)
    opening_area = np.count_nonzero(opening)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, (10, 70, 100), (30, 255, 255))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    orange = cv2.morphologyEx(orange, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(orange, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not 0.12 * diameter <= max(w, h) <= 0.56 * diameter:
            continue
        area = cv2.contourArea(contour)
        if not 0.012 * opening_area < area < 0.25 * opening_area:
            continue
        if min(w, h) < 0.25 * max(w, h) or area < 0.4 * w * h:
            continue
        blob = np.zeros((h, w), np.uint8)
        cv2.drawContours(blob, [contour], -1, 255, -1, offset=(-x, -y))
        overlap = cv2.bitwise_and(blob, opening[y:y+h, x:x+w])
        if cv2.countNonZero(overlap) >= 0.91 * cv2.countNonZero(blob):
            return True
    return False


def assess_cup_result(before_bgr, after_bgr, rim_ellipse):
    """Compare views taken at the same observation pose before and after release."""
    if before_bgr is None or after_bgr is None or before_bgr.shape != after_bgr.shape:
        return False
    return (cup_contains_ball(after_bgr, rim_ellipse)
            and not cup_contains_ball(before_bgr, rim_ellipse))
