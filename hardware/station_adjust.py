"""Register a small displacement of the same red cup to the Group 9 short toss."""
from itertools import product

import numpy as np

import sim_deploy as sd


# Independent reconstructions of the same stationary lip in the successful run.
RIM_CENTERS = np.array([[.1110, -.4046, .1513], [.1042, -.4247, .1230]])
RIM_HEIGHT_BOUND = .156
CENTER_ALLOWANCE = .030  # 50 mm mouth radius minus the 20 mm ball radius

# Outward-rounded CAD extrema of the connector, fixed gripper, and moving jaw.
JAW_BOXES = (
    (4, [-.0151, -.0194, -.0359], [.0305, .0204, -.0109]),
    (4, [-.0353, -.0281, -.1045], [.0300, .0241, .0011]),
    (5, [-.0123, -.0821, -.0052], [.0100, .0100, .0429]),
)


def _frames(angles):
    t = np.tile(np.eye(4), (len(angles), 1, 1))
    t[:, 2, 3] = .001
    frames = []
    for axis, (before, after) in enumerate(sd._FRAMES[:angles.shape[1]]):
        rot = np.tile(np.eye(4), (len(angles), 1, 1))
        s, c = np.sin(angles[:, axis]), np.cos(angles[:, axis])
        rot[:, 0, 0], rot[:, 1, 1] = c, c
        rot[:, 0, 1], rot[:, 1, 0] = -s, s
        t = t @ before @ rot @ after
        frames.append(t)
    return frames


def _tips(angles):
    frame = _frames(angles)[-1]
    return frame[:, :3, :3] @ sd.TIP + frame[:, :3, 3]


def _joint_offsets(rows, shift, pan_only):
    # Use the middle of the measured gripper-opening window. A constant sweep
    # offset preserves each joint's recorded increments and release timing.
    contact = np.flatnonzero(rows[:, 5] >= 2460)[0]
    q = np.deg2rad((rows[contact, :5] - sd.CENTER) * sd.DEG_PER_TICK)
    start = sd.tip_position(q)
    target = start + np.r_[shift, 0.]
    corrected = q.copy()
    corrected[0] += sd.angle_of(target[:2]) - sd.angle_of(start[:2])
    if not pan_only:
        unit = sd.radial(corrected[0])

        def radial_height(angles):
            tip = sd.tip_position(angles)
            return np.array([tip[:2] @ unit, tip[2]])

        desired = np.array([target[:2] @ unit, target[2]])
        step = np.eye(5)[1:4] * .0001
        for _ in range(6):
            point = radial_height(corrected)
            jac = np.column_stack([(radial_height(corrected + d) - point) / .0001 for d in step])
            corrected[1:4] += np.linalg.lstsq(jac, desired - point, rcond=None)[0]
        if np.linalg.norm(radial_height(corrected) - desired) > .001:
            raise ValueError("The local radial cup correction is unreachable.")
    change = np.rad2deg(corrected - q)
    if abs(change[0]) > 3.5 or np.max(np.abs(change[1:4])) > 12 or abs(change[1:4].sum()) > 9:
        raise ValueError("The cup displacement would move the arm beyond the local toss envelope.")
    return np.rint(change / sd.DEG_PER_TICK).astype(int)


def _shifted_records(recordings, offsets):
    adjusted = {}
    for phase, record in recordings.items():
        rows = np.array(record["positions"], dtype=int)
        if phase == "sweep":
            rows[:, :5] += offsets
        else:
            lift = rows[:, 1].copy()
            blend = (lift - lift[0]) / (lift[-1] - lift[0])
            if phase == "return":
                blend = 1. - blend
            rows[:, :5] += np.rint(blend[:, None] * offsets).astype(int)
        adjusted[phase] = dict(record, positions=rows.tolist())
    return adjusted


def _landing_errors(q, grip, centers):
    # Physical lag of 40–120 ms after initial gripper response, with up to
    # 120 ms of arm lag. Joint registration and load can shift each axis by 1°.
    a = np.flatnonzero(grip >= 2434)[0] + 2
    b = np.flatnonzero(grip >= 2472)[0] + 6
    window = np.arange(max(2, a - 6), b + 1)
    biases = np.deg2rad(list(product([-1., 1.], repeat=5)))[:, None, :]
    def positions(indices):
        samples = q[indices] + biases
        return _tips(samples.reshape(-1, 5)).reshape(len(biases), len(indices), 3)
    p = positions(window)
    velocity = (positions(window + 2) - positions(window - 2)) / (4 * sd.tr.PERIOD)
    worst = []
    for cup in centers:
        errors = []
        for fraction in (.85, 1.):
            v = velocity * fraction
            flight = (v[..., 2] + np.sqrt(v[..., 2] ** 2 + 19.62 * (p[..., 2] - cup[2]))) / 9.81
            land = p[..., :2] + v[..., :2] * flight[..., None]
            errors.append(np.linalg.norm(land - cup[:2], axis=-1).max())
        worst.append(float(max(errors)))
    return worst


def _clearance(arm, grip, centers, uncertainty):
    table = np.inf
    rim = np.inf
    def account(lower, upper):
        nonlocal table, rim
        table = min(table, lower[:, 2].min())
        for cup in centers:
            dxy = np.maximum(np.maximum(lower[:, :2] - cup[:2], cup[:2] - upper[:, :2]), 0.)
            near = np.linalg.norm(dxy, axis=1) < .064 + uncertainty
            if near.any():
                rim = min(rim, lower[near, 2].min() - RIM_HEIGHT_BOUND)

    jaw = sd.SIM_CLOSED + (sd.SIM_OPEN - sd.SIM_CLOSED) * (grip - 2409) / (3039 - 2409)
    for angle in (jaw, np.full_like(jaw, sd.SIM_CLOSED), np.full_like(jaw, sd.SIM_OPEN), np.full_like(jaw, .65)):
        frames = _frames(np.column_stack((arm, angle)))
        for index, lo, hi in JAW_BOXES:
            corners = np.array(list(product(*zip(lo, hi))))
            box = frames[index][:, :3, :3] @ corners.T + frames[index][:, :3, 3, None]
            account(box.min(axis=2), box.max(axis=2))
    for k in range(1, 4):
        a, b = frames[k][:, :3, 3], frames[k+1][:, :3, 3]
        # Cover the full 43 mm arm-link capsule between sampled centers.
        radius = .043 + np.linalg.norm(b - a, axis=1).max() / 34
        for u in np.linspace(0, 1, 18):
            c = a + u * (b - a)
            account(c - radius, c + radius)
    tip = _tips(arm)
    account(tip - .020, tip + .020)
    return float(table), float(rim)


def _candidate_offsets(sweep, shift, centers, uncertainty):
    rows = np.asarray(sweep["positions"])
    plan = sd.tr.make_plan(sweep, 1., 32., verbose=False)
    raw = np.array([[r[j] for j in sd.JOINTS] for r in plan["targets"]])
    heading = sd.angle_of(centers.mean(axis=0)[:2])
    options = [(np.zeros(2), True), (np.zeros(2), False)]
    if np.linalg.norm(shift) > .001:
        # A 5 mm neighborhood spans the reconstruction uncertainty of this cup.
        # Balance the two possible lip centers while keeping the very same sweep.
        for radial, tangent in product((-.004, -.002, 0., .002, .004), (-.003, 0., .003)):
            trim = radial * sd.radial(heading) + tangent * sd.tangential(heading)
            options.append((trim, False))
    feasible = {}
    for trim, pan_only in options:
        try:
            ticks = _joint_offsets(rows, shift + trim, pan_only)
        except ValueError:
            continue
        key = tuple(ticks)
        if key in feasible:
            continue
        angles = np.deg2rad((raw[:, :5] + ticks - sd.CENTER) * sd.DEG_PER_TICK)
        errors = _landing_errors(angles, raw[:, 5], centers)
        worst = max(errors)
        if worst + uncertainty < CENTER_ALLOWANCE:
            feasible[key] = (worst, ticks, trim)
            if pan_only and CENTER_ALLOWANCE - worst - uncertainty >= .004:
                break
    return sorted(feasible.values(), key=lambda entry: entry[0])


def adjust_cup_recordings(recordings, delta_xy_m, *, uncertainty_m=.003):
    """Correct only the proven short toss for a small measured translation on the same table.

    The input xy is the displacement of this cup from the recorded station, in metres
    in the base frame. Use both registered wrist views before calling this function.
    """
    shift = np.asarray(delta_xy_m, dtype=float)
    if (shift.shape != (2,) or not np.isfinite(shift).all() or np.linalg.norm(shift) > .025
            or not .001 <= uncertainty_m <= .007):
        raise ValueError("Cup shift or measurement uncertainty exceeds the local station envelope.")
    centers = RIM_CENTERS + np.r_[shift, 0.]
    for _, offsets, trim in _candidate_offsets(recordings["sweep"], shift, centers, uncertainty_m):
        result = _shifted_records(recordings, offsets)
        geometry = {}
        for name in ("sweep", "prepare", "return"):
            record = result[name]
            plan = sd.tr.make_plan(record, 1., 32. if name == "sweep" else 10., verbose=False)
            raw = np.array([[r[j] for j in sd.JOINTS] for r in plan["targets"]])
            for i, joint in enumerate(sd.JOINTS):
                cal = record["calibration"][joint]
                if raw[:, i].min() < cal["range_min"] + 40 or raw[:, i].max() > cal["range_max"] - 40:
                    raise ValueError("Adjusted motion approaches an encoder limit.")
            arm = np.deg2rad((raw[:, :5] - sd.CENTER) * sd.DEG_PER_TICK)
            if np.any(arm < sd.ARM_LIMITS[:, 0] + .04) or np.any(arm > sd.ARM_LIMITS[:, 1] - .04):
                raise ValueError("Adjusted motion approaches a model joint limit.")
            if name == "sweep":
                errors = _landing_errors(arm, raw[:, 5], centers)
                if max(errors) + uncertainty_m >= CENTER_ALLOWANCE:
                    break
            table, lip = _clearance(arm, raw[:, 5], centers, uncertainty_m)
            if min(table, lip) < .030:
                break
            geometry[name] = {"table_m": table, "rim_m": lip}
        else:
            return result, {"cup_shift_xy_m": shift.tolist(), "uncertainty_m": float(uncertainty_m),
                            "aim_trim_xy_m": trim.tolist(),
                            "joint_adjustment_deg": (offsets * sd.DEG_PER_TICK).tolist(),
                            "landing_error_bounds_m": errors, "minimum_margin_m": CENTER_ALLOWANCE - max(errors) - uncertainty_m,
                            "clearance": geometry}
    raise ValueError("The local adjustment cannot place the modeled ball inside both cup estimates.")
