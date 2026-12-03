"""Locate a red cup with a light interior in a BGR wrist-camera image."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CupCandidate:
    """Pixel measurements. A body observation gives a direction for the next view."""

    kind: str
    center: tuple[float, float]
    body_bbox: tuple[int, int, int, int]
    rim_ellipse: tuple | None
    score: float


def _elliptical_edges(image):
    edges = cv2.Canny(cv2.GaussianBlur(image, (3, 3), 0), 25, 70)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    for contour in contours:
        if len(contour) < 32:
            continue
        center, axes, angle = ellipse = cv2.fitEllipse(contour)
        if min(axes) < 3 or max(axes) > 2 * max(image.shape[:2]):
            continue
        a = np.deg2rad(angle)
        rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        unit = (contour[:, 0, :] - center) @ rotation * (2 / np.asarray(axes))
        error = abs(np.linalg.norm(unit, axis=1) - 1)
        if np.quantile(error, 0.85) > 0.10:
            continue
        arc = unit[error < 0.10]
        angles = np.arctan2(arc[:, 1], arc[:, 0])
        sectors = np.floor((angles + np.pi) * 36 / (2 * np.pi)).astype(int) % 36
        coverage = len(np.unique(sectors)) / 36
        if coverage >= 0.38:
            yield ellipse, rotation, coverage


def _ring_samples(center, vectors, scale, shape):
    xy = np.rint(np.asarray(center) + scale * vectors).astype(int)
    valid = (xy[:, 0] >= 0) & (xy[:, 0] < shape[1]) & (xy[:, 1] >= 0) & (xy[:, 1] < shape[0])
    return xy[valid, 1], xy[valid, 0], valid


def _candidate(ellipse, rotation, coverage, labels, label, box, light):
    center, axes, _ = ellipse
    x, y, w, h = box
    short, long = sorted(axes)
    if not 0.32 * max(w, h) <= long <= 1.75 * max(w, h):
        return None
    if abs(center[0] - (x + w / 2)) > long or abs(center[1] - (y + h / 2)) > long:
        return None

    # Sample around the fitted opening; the camera may be rolled or mounted upside down.
    theta = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    vectors = (np.column_stack((np.cos(theta), np.sin(theta))) * (np.asarray(axes) / 2)) @ rotation.T
    exterior = np.zeros(len(theta), dtype=bool)
    sampled = np.zeros(len(theta), dtype=bool)
    for scale in (1.07, 1.15, 1.26):
        rows, cols, valid = _ring_samples(center, vectors, scale, labels.shape)
        sampled |= valid
        exterior[valid] |= labels[rows, cols] == label
    if np.count_nonzero(exterior) < 7:
        return None
    support = np.mean(exterior[sampled])
    if support < 0.18:
        return None

    # A white lining acquires pale pink and gray tones in a red cup and under the wrist camera.
    interior = []
    for scale in (0.2, 0.5, 0.78, 0.90):
        rows, cols, _ = _ring_samples(center, vectors, scale, labels.shape)
        interior.extend(light[rows, cols])
    if len(interior) < 40 or np.mean(interior) < 0.76:
        return None

    _, _, visible = _ring_samples(center, vectors, 1.02, labels.shape)
    measured = coverage >= 0.88 and visible.all() and short / long >= 0.26
    score = 0.45 * coverage + 0.25 * support + 0.20 * np.mean(interior) + 0.10 * min(long / max(w, h), 1.5) / 1.5
    if measured:
        return CupCandidate('rim', center, box, ellipse, float(score))
    if coverage < 0.5 and visible.all():
        return None
    return CupCandidate('body', (x + w / 2, y + h / 2), box, None, float(score))


def detect_red_white_cups(image):
    """Return cups ranked by visible rim geometry, then by red-body and light-interior evidence."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 90, 45), (6, 255, 255)) | cv2.inRange(hsv, (167, 90, 45), (179, 255, 255))
    light = (hsv[:, :, 1] <= 85) & (hsv[:, :, 2] >= 90)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, kernel)
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(red)
    observations = []
    boundaries = None
    for label in range(1, count):
        x, y, w, h, area = map(int, stats[label])
        if min(w, h) < 10 or area < max(100, 0.15 * w * h):
            continue
        component = (labels[y:y+h, x:x+w] == label).astype(np.uint8)
        thickness = cv2.distanceTransform(np.pad(component, 1), cv2.DIST_L2, 3)
        if thickness.max() < max(2.5, 0.035 * max(w, h)):
            continue
        if boundaries is None:
            boundaries = list(_elliptical_edges(image))
        candidates = []
        for ellipse, rotation, coverage in boundaries:
            observation = _candidate(ellipse, rotation, coverage, labels, label, (x, y, w, h), light)
            if observation is not None:
                candidates.append(observation)
        if candidates:
            observations.append(max(candidates, key=lambda item: (item.kind == 'rim', item.score)))
    return sorted(observations, key=lambda item: (item.kind == 'rim', item.score), reverse=True)
