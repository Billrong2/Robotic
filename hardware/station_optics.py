"""Estimate a small translation of the Group 9 near cup from two wrist views."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

import sim_deploy as sd
from cup_vision import detect_red_white_cups


_MODELS = Path(__file__).parent / "fixtures" / "station_camera_models.json"
_VIEWS = ("cup", "carry")
_ANGLES = np.linspace(0, 2 * np.pi, 120, endpoint=False)
_RING = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES), np.zeros_like(_ANGLES)))


def _ellipse(value):
    if isinstance(value, dict):
        value = value["center_px"], value["axes_px"], value["angle_deg"]
    center, axes, angle = value
    v = np.array([*center, *axes, angle], dtype=float)
    if (v.shape != (5,) or not np.isfinite(v).all() or min(axes) <= 0
            or axes[0] > axes[1]):
        raise ValueError("Expected a finite OpenCV ellipse, with its shorter axis first.")
    return v


def _matches_reference(value, reference):
    a, b = _ellipse(value), _ellipse(reference)
    angle = abs((a[4] - b[4] + 90) % 180 - 90)
    scale = a[2:4] / b[2:4]
    return (np.linalg.norm(a[:2] - b[:2]) <= 65 and np.all((scale >= 0.78) & (scale <= 1.25))
            and angle <= 12)


def select_station_rim(frame, reference_ellipse):
    """Match exactly one complete, similarly sized near-cup rim in a 640 x 480 BGR frame."""
    if frame is None or frame.shape != (480, 640, 3):
        raise ValueError("The station requires a 640 x 480 BGR wrist frame.")
    matches = [hit.rim_ellipse for hit in detect_red_white_cups(frame)
               if hit.kind == "rim" and _matches_reference(hit.rim_ellipse, reference_ellipse)]
    if len(matches) != 1:
        raise ValueError(f"Expected one matching near-cup rim, found {len(matches)}.")
    return matches[0]


def _gripper_pose(joints):
    ticks = np.array([joints[name] for name in sd.ARM], dtype=float)
    if not np.isfinite(ticks).all() or np.any((ticks < 0) | (ticks > 4095)):
        raise ValueError("Invalid arm encoder counts in cup observation.")
    return sd.gripper_frame(np.deg2rad((ticks - sd.CENTER) / sd.TICKS_PER_DEG))


def _project_rim(gripper, model, shift, principal):
    grip_rotation = gripper[:3, :3]
    camera_rotation = grip_rotation @ model["gripper_from_camera_rotation"]
    camera_origin = gripper[:3, 3] + grip_rotation @ model["camera_in_gripper_m"]
    center = np.array(model["reference_center_m"]) + [*shift, 0.0]
    points = center + _RING * model["rim_radius_m"]
    camera = (points - camera_origin) @ camera_rotation
    if np.min(camera[:, 2]) <= 0:
        raise ValueError("The reference cup is behind this wrist pose.")
    uv = camera[:, :2] / camera[:, 2, None]
    scale = 1 + model["k1"] * (uv * uv).sum(axis=1)
    pixels = principal + model["focal_px"] * uv * scale[:, None]
    return _ellipse(cv2.fitEllipse(pixels.astype(np.float32)))[:4]


def _fit_xy(residual):
    # A 0.1 mm displacement resolves the pixel changes through OpenCV's float32 ellipse fit.
    def jacobian(position):
        h = 0.0001 * np.eye(2)
        return np.column_stack([(residual(position + step) - residual(position - step)) / 0.0002
                                for step in h])

    fit = least_squares(residual, np.zeros(2), jac=jacobian, bounds=(-0.06, 0.06))
    if not fit.success:
        raise ValueError("The two-view near-cup position fit did not converge.")
    return fit.x


def estimate_station_shift(reference_views, measured_views):
    """Return the base-frame XY shift in metres for the same upright near cup on the table.

    Each mapping has 'cup' and 'carry', each with 'joints' (raw encoders) and
    'ellipse' (OpenCV ellipse or station profile ellipse). Both reference views
    refer to the original Group 9 near-cup position in the camera model fixture.
    uncertainty_m is a repeatability allowance for this displacement, in metres.
    Its floor covers the approximately 3–4 mm equivalent residuals observed
    during the earlier cup move. It excludes error in the absolute cup height.
    """
    calibration = json.loads(_MODELS.read_text())
    principal = np.array(calibration["principal_point_px"])
    poses, observed = {}, {}
    for view in _VIEWS:
        before, after = reference_views[view], measured_views[view]
        if not _matches_reference(after["ellipse"], before["ellipse"]):
            raise ValueError(f"The {view} rim moved outside the calibrated image region.")
        for name in sd.ARM:
            if abs(after["joints"][name] - before["joints"][name]) > 25:
                raise ValueError(f"The {view} camera pose differs from its recorded pose.")
        poses[view] = _gripper_pose(before["joints"]), _gripper_pose(after["joints"])
        observed[view] = _ellipse(after["ellipse"])[:4] - _ellipse(before["ellipse"])[:4]
    for views in (reference_views, measured_views):
        pan_delta = abs(views["cup"]["joints"]["shoulder_pan"] - views["carry"]["joints"]["shoulder_pan"])
        if pan_delta < 110:
            raise ValueError("Two distinct camera viewpoints are required.")

    shifts, centers, residuals, view_estimates = {}, {}, {}, []
    for key, model in calibration["models"].items():
        previous = {view: _project_rim(poses[view][0], model, [0.0, 0.0], principal)
                    for view in _VIEWS}

        def displacement_error(shift, view):
            return _project_rim(poses[view][1], model, shift, principal) - previous[view] - observed[view]

        def weighted(shift, view):
            return displacement_error(shift, view) * [1.0, 1.0, 0.5, 0.5]

        shift = _fit_xy(lambda d: np.concatenate([weighted(d, view) for view in _VIEWS]))
        errors = {view: displacement_error(shift, view) for view in _VIEWS}
        for view, error in errors.items():
            if np.linalg.norm(error[:2]) > 9 or np.max(np.abs(error[2:])) > 10:
                raise ValueError(f"The {view} rim shape and motion disagree with a tabletop translation.")
            view_estimates.append(_fit_xy(lambda d: weighted(d, view)))
        shifts[key] = shift.tolist()
        centers[key] = (np.array(model["reference_center_m"]) + [*shift, 0.0]).tolist()
        residuals[key] = {view: error.tolist() for view, error in errors.items()}

    nominal = np.mean(list(shifts.values()), axis=0)
    spread = max(np.linalg.norm(estimate - nominal) for estimate in view_estimates)
    if spread > 0.008 or np.linalg.norm(nominal) > 0.035:
        raise ValueError("Cup measurements exceed the local displacement or view consistency limits.")
    return {"delta_xy_m": nominal.tolist(), "uncertainty_m": float(0.004 + spread),
            "model_delta_xy_m": shifts, "target_centers_m": centers, "residuals_px": residuals}
