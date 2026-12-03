#!/usr/bin/env python3
"""Deploy the simulated pickup + Kobe throw (kobe_throw/, Isaac Lab) on a real SO-101.

The simulation "policy" is an open-loop joint trajectory: a fixed IK pickup, the retimed
Kobe arm reference and six CEM-optimised parameters, saved at 60 Hz in episode_500000.npz.
This script maps that trajectory to raw encoder ticks and plays it with the safety checks
of teach_replay.py, in three segments that you confirm one by one:

  pickup   0.0-4.5 s  hover above the ball, descend, close the gripper, lift
  prepare  4.5-7.6 s  carry the ball to the Kobe ready pose
  swing    7.6 s-end  shooting swing, gripper release, follow-through

Commands
  run               Guided deployment: measure grip -> zero pose check -> hover -> pickup -> prepare -> swing.
  pose              Move slowly to one sim pose (zero, hover, pick, lift, ready, follow) and hold.
  convert           Offline: convert and speed-check the trajectory with a calibration file. No hardware.
  release           Turn torque off (support the arm first).
  camera-check      Save one annotated frame from --camera to find the wrist camera. No arm motion.
  vision-calibrate  One-time: ball placed once at the sim position; measures the wrist-camera image Jacobians.
  grasp-calibrate   One-time: find the ball, then you guide the open fingers onto it; saves the grasp offset.
  cup-calibrate     One-time: red cup placed straight ahead at a measured distance; calibrates the cup view.
  find-cup          Sweep for the cup and report its direction and distance from the base.
  cup-throw         Autonomous: find the cup, aim the kept Kobe throw at it, pick the ball, throw it in.
  vision            Autonomous: search the table with the wrist camera, pick the ball, throw. No prompts.

Joint mapping (sim radians -> raw ticks)
  arm      raw = 2047 + sign * (sim_deg + offset_deg) * 4096 / 360
           LeRobot calibration stores its "middle" pose as 2047. This mapping is only valid
           when that middle pose was the sim zero pose: upper arm vertical, forearm horizontal
           pointing forward, wrist straight, gripper pointing forward, base facing forward.
           Signs follow LeIsaac (sim and LeRobot both increase in the same direction).
           Small corrections go in a --mapping JSON: {"sign": {...}, "offset_deg": {...}}.
  gripper  linear between the sim closed command (0.10 rad) -> measured grip on the ball,
           and the sim open command (1.2 rad) -> LeIsaac's mapping onto the calibrated range.

Real-hardware limits
  The simulated swing reaches 250-340 deg/s (the sim motor limit). Replay is capped at
  --max-arm-speed (default 90 deg/s, at most 180), so the swing runs at a fraction of sim
  speed and the ball will fly much shorter than in simulation.
"""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

import teach_replay as tr
from so101_home_and_toss import (DEG_PER_TICK, GRIPPER, JOINTS, capture, in_range, print_positions,
                                 read_individually, save_json, write_joint)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_EPISODE = ROOT / 'artifacts/kobe_throw/run_001/demos/episode_500000.npz'
OUT = HERE / 'sim_deploy'

SIM_HZ = 60
CENTER = 2047
ARM = JOINTS[:-1]
TICKS_PER_DEG = 1 / DEG_PER_TICK
SIM_CLOSED, SIM_OPEN = 0.10, 1.2          # rad, gripper commands in kobe_throw/env.py
SIM_GRIPPER_DEG = (-10.0, 100.0)          # USD gripper limits used by LeIsaac
GRIPPER_RATE = 90.0                       # deg/s, rate limit applied to the gripper command
GRIP_SQUEEZE_DEG = 3.0                    # commanded this far past the measured ball contact
MAX_OFFSET_DEG = 30.0
FAR_START = 180.0                         # deg: approach moves here are confirmed by the operator
COUNTDOWN = 3.0
SEGMENTS = (('pickup', 0.0, 4.5), ('prepare', 4.5, 7.6), ('swing', 7.6, None))
POSE_TIMES = {'hover': 0.0, 'pick': 1.5, 'lift': 4.0, 'ready': 7.6, 'follow': 9.0}
STEPS = ('zero', 'hover', 'pickup', 'prepare', 'swing')
# Throw phase: the swing at 0.6 peaks at ~206 deg/s (wrist_roll) and ~198 deg/s (elbow), so prepare
# and swing get their own joint-speed cap; every other move stays under --max-arm-speed (90).
# 230 deg/s lets the aim use swing speeds up to ~0.66 (wrist_roll peaks at 344 deg/s at full speed).
PREPARE_SPEED, SWING_SPEED, THROW_MAX_ARM_SPEED = 0.8, 0.6, 230.0
THROW_BURST_LOAD = 950  # of 1000: allowed for at most teach_replay.BURST_SECONDS during prepare/swing


# ---------------------------------------------------------------- mapping

def load_mapping(path=None):
    mapping = {'sign': dict.fromkeys(ARM, 1), 'offset_deg': dict.fromkeys(ARM, 0.0)}
    if path:
        user = json.loads(Path(path).read_text(encoding='utf-8'))
        for key in mapping:
            unknown = set(user.get(key, {})) - set(ARM)
            if unknown:
                raise ValueError(f'Unknown joints in mapping {key}: {sorted(unknown)}')
            mapping[key].update(user.get(key, {}))
    for name in ARM:
        if mapping['sign'][name] not in (1, -1):
            raise ValueError(f'{name}: sign must be 1 or -1')
        if abs(float(mapping['offset_deg'][name])) > MAX_OFFSET_DEG:
            raise ValueError(f'{name}: offset above {MAX_OFFSET_DEG:g} deg means the calibration is wrong; recalibrate')
    return mapping


def check_calibration(calibration):
    """Return reasons why this calibration cannot be mapped to the simulator."""
    problems = []
    for name in ARM:
        if name == 'wrist_roll':
            continue
        low, high = calibration[name]['range_min'], calibration[name]['range_max']
        if low < 100 or high > 3995:
            problems.append(f'{name} range [{low}, {high}] spans almost a full turn '
                            '(the calibration middle pose was not the middle of this joint)')
        elif not low < CENTER < high:
            problems.append(f'{name} range [{low}, {high}] does not contain the middle pose {CENTER}')
    return problems


def gripper_anchors(calibration, closed_raw=None):
    grip = calibration[GRIPPER]
    span = grip['range_max'] - grip['range_min']

    def leisaac(rad):
        degrees = math.degrees(rad)
        return grip['range_min'] + (degrees - SIM_GRIPPER_DEG[0]) / (SIM_GRIPPER_DEG[1] - SIM_GRIPPER_DEG[0]) * span

    opened = leisaac(SIM_OPEN)
    closed = leisaac(SIM_CLOSED) if closed_raw is None else float(closed_raw)
    if not grip['range_min'] <= closed < opened <= grip['range_max']:
        raise ValueError(f'Gripper anchors closed={closed:.0f}, open={opened:.0f} are outside the calibrated range')
    if (opened - closed) * DEG_PER_TICK < 10:
        raise ValueError('Gripper open position must be at least 10 degrees beyond the grip on the ball')
    return closed, opened


def convert(episode_path, calibration, mapping, closed_raw=None, arm_source='q'):
    """Return sim time, raw ticks (N x 6) and gripper anchors for the whole episode."""
    data = np.load(episode_path, allow_pickle=False)
    q, action = data['q'][:, 0].astype(float), data['action'][:, 0].astype(float)
    if q.shape[1] != len(JOINTS):
        raise ValueError('Episode must contain six joints')
    # q is what the simulated motors achieved (speed-limited, smooth); action is the raw command.
    arm = (q if arm_source == 'q' else action)[:, :len(ARM)]
    sign = np.array([mapping['sign'][name] for name in ARM], dtype=float)
    offset = np.array([mapping['offset_deg'][name] for name in ARM], dtype=float)
    arm_raw = CENTER + sign * (np.degrees(arm) + offset) * TICKS_PER_DEG

    closed, opened = gripper_anchors(calibration, closed_raw)
    command = closed + (action[:, -1] - SIM_CLOSED) / (SIM_OPEN - SIM_CLOSED) * (opened - closed)
    step = GRIPPER_RATE * TICKS_PER_DEG / SIM_HZ
    gripper = command.copy()
    for i in range(1, len(gripper)):  # the sim release is a one-frame step; real servos need a ramp
        gripper[i] = gripper[i - 1] + np.clip(command[i] - gripper[i - 1], -step, step)

    raw = np.rint(np.column_stack([arm_raw, gripper])).astype(int)
    for row in raw:
        in_range(dict(zip(JOINTS, (int(v) for v in row))), calibration)
    times = np.arange(len(raw)) / SIM_HZ
    return times, raw, {'gripper_closed_raw': int(round(closed)), 'gripper_open_raw': int(round(opened))}


def segment_recordings(times, raw, calibration, usb_serial, port, meta, episode_path):
    recordings = {}
    for name, start, end in SEGMENTS:
        mask = times >= start - 1e-9
        if end is not None:
            mask &= times <= end + 1e-9
        index = np.flatnonzero(mask)
        recordings[name] = {
            'format': 'so101-teach-v1', 'source': f'sim:{episode_path}', 'segment': name,
            'sim_start_s': start, 'created_utc': datetime.now(timezone.utc).isoformat(),
            'port': port, 'usb_serial': usb_serial, 'calibration': calibration, 'joints': list(JOINTS),
            't': np.round(times[index] - times[index[0]], 4).tolist(), 'positions': raw[index].tolist(), **meta,
        }
    return recordings


def named_poses(times, raw, mapping):
    poses = {name: dict(zip(JOINTS, map(int, raw[min(len(raw) - 1, round(t * SIM_HZ))])))
             for name, t in POSE_TIMES.items()}
    zero = {name: int(round(CENTER + mapping['sign'][name] * mapping['offset_deg'][name] * TICKS_PER_DEG))
            for name in ARM}
    poses['zero'] = zero | {GRIPPER: poses['hover'][GRIPPER]}
    return poses


# ---------------------------------------------------------------- hardware steps

def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')


def go_to(bus, port, usb_serial, calibration, pose, label, countdown=None, rate=None):
    """Move to one pose and hold it; `rate` is the average joint speed in deg/s (default: slow)."""
    in_range(pose, calibration)
    recording = {'usb_serial': usb_serial, 'calibration': calibration}
    plan = {'targets': [pose, pose], 'commanded': [[0.0] * len(JOINTS)] * 2, 'speed': 1.0,
            'arm_ticks': tr.SERVO_SPEED, 'gripper_ticks': tr.SERVO_SPEED}
    tr.replay(bus, port, usb_serial, recording, plan, HERE / 'logs' / f'sim_pose_{label}_{stamp()}.csv',
              return_to_start=False, countdown=COUNTDOWN if countdown is None else countdown,
              max_start_offset=FAR_START, label=f'Move to {label} pose', approach_rate=rate)


def search_rate(args):
    """Average deg/s for vision moves: --search-speed is the peak as a fraction of --max-arm-speed
    (the same scale as the segment speeds); the smoothstep peak is 1.5x the average."""
    return getattr(args, 'search_speed', SEARCH_SPEED) * args.max_arm_speed / 1.5


def segment_speed(args, name):
    """(speed factor, joint speed cap in deg/s) for a sim segment.

    pickup uses --pickup-speed under --max-arm-speed; the throw phase (prepare, swing) uses
    --prepare-speed / --swing-speed under the higher --throw-max-arm-speed.
    """
    throw_cap = getattr(args, 'throw_max_arm_speed', THROW_MAX_ARM_SPEED)
    if name == 'prepare':
        return getattr(args, 'prepare_speed', PREPARE_SPEED), throw_cap
    if name == 'swing':
        return args.swing_speed, throw_cap
    return args.pickup_speed, args.max_arm_speed


def play_segment(bus, port, usb_serial, recording, speed, max_arm_speed, countdown=None, approach_rate=None):
    name = recording['segment']
    # The throw phase needs short torque bursts to accelerate; other segments keep the normal limit.
    burst = THROW_BURST_LOAD if name in ('prepare', 'swing') else None
    plan = tr.make_plan(recording, speed, max_arm_speed, verbose=False, burst_load_limit=burst)
    tr.replay(bus, port, usb_serial, recording, plan, HERE / 'logs' / f'sim_{name}_{stamp()}.csv',
              return_to_start=False, countdown=COUNTDOWN if countdown is None else countdown,
              max_start_offset=FAR_START, label=f'Segment {name} at {speed:.0%} speed',
              approach_rate=approach_rate)


def measure_grip(bus, port, usb_serial, calibration, ask):
    if any(read_individually(bus, 'Torque_Enable').values()):
        tr.release_torque(bus)
        if any(read_individually(bus, 'Torque_Enable').values()):
            raise RuntimeError('Torque must be off to measure the grip')
    ask('\nPut the ball between the fingers and close the gripper on it by hand, without force. '
        'Press Enter to read the gripper...')
    contact = read_individually(bus, 'Present_Position')[GRIPPER]
    low = calibration[GRIPPER]['range_min']
    if (contact - low) * DEG_PER_TICK < GRIP_SQUEEZE_DEG + 2:
        raise RuntimeError(f'Gripper reads {contact}, almost fully closed: is the ball in the gripper?')
    closed = contact - round(GRIP_SQUEEZE_DEG * TICKS_PER_DEG)
    print(f'Ball contact at raw {contact}; grip command will be {closed} ({GRIP_SQUEEZE_DEG:g} deg tighter).')
    ask('Take the ball out again and press Enter...')
    return closed


def prepare_run(bus, args, ask):
    snapshot = capture(bus, args.port, args.usb_serial)
    calibration = snapshot['calibration']
    print_positions(snapshot)
    problems = check_calibration(calibration)
    if problems:
        raise RuntimeError('Calibration cannot be mapped to the simulator:\n  ' + '\n  '.join(problems) +
                           '\nRe-run lerobot-calibrate; in its first step hold the arm in the sim zero pose '
                           '(see python sim_deploy.py --help).')
    mapping = load_mapping(args.mapping)
    closed = args.grip_closed_raw
    if closed is None:
        closed = measure_grip(bus, args.port, args.usb_serial, calibration, ask)
    times, raw, meta = convert(args.episode, calibration, mapping, closed, args.arm_source)
    recordings = segment_recordings(times, raw, calibration, args.usb_serial, args.port, meta, args.episode)
    folder = OUT / stamp()
    for name, recording in recordings.items():
        save_json(folder / f'{name}.json', recording)
    for name, recording in recordings.items():
        speed, cap = segment_speed(args, name)
        print(f'\n--- {name} ---')
        tr.make_plan(recording, speed, cap)  # raises if the speed is not allowed
    return calibration, recordings, named_poses(times, raw, mapping)


def run_sequence(bus, args, calibration, recordings, poses, ask):
    def step(message):
        answer = ask(message).strip().lower()
        if answer == 'q':
            raise KeyboardInterrupt
        return answer

    first = STEPS.index(getattr(args, 'start', 'zero'))

    def active(name):
        return STEPS.index(name) >= first

    if first > 0:
        step(f'Starting at "{STEPS[first]}": the arm moves slowly from where it is to that segment\'s '
             'start pose. Enter to continue, q to stop: ')

    if active('zero'):
        print('\n=== 1/5 zero pose check ===')
        go_to(bus, args.port, args.usb_serial, calibration, poses['zero'], 'zero')
        if step('Does the arm match the sim zero pose: upper arm vertical, forearm horizontal pointing '
                'forward, wrist straight? [y = yes / q = stop]: ') != 'y':
            print('Mapping not confirmed. Recalibrate (middle pose = sim zero pose) or adjust --mapping offsets.')
            return 1

    if active('hover'):
        print('\n=== 2/5 hover ===')
        go_to(bus, args.port, args.usb_serial, calibration, poses['hover'], 'hover')
        step('Place the ball on the table directly under the open gripper (sim: about 20 cm in front of the '
             'base rotation axis). Press Enter when ready, q to stop: ')

    if active('pickup'):
        print('\n=== 3/5 pickup ===')
        play_segment(bus, args.port, args.usb_serial, recordings['pickup'], *segment_speed(args, 'pickup'))
        step('Is the ball held in the gripper? Enter to continue, q to stop: ')

    if active('prepare'):
        print('\n=== 4/5 prepare ===')
        play_segment(bus, args.port, args.usb_serial, recordings['prepare'], *segment_speed(args, 'prepare'))
        step(f'Ready to throw at {args.swing_speed:.0%} of sim speed. Clear the area in front of the arm. '
             'Enter to throw, q to stop: ')

    print('\n=== 5/5 swing ===')
    play_segment(bus, args.port, args.usb_serial, recordings['swing'], *segment_speed(args, 'swing'))
    answer = step('Throw finished. z = move slowly back to the zero pose, r = release torque, '
                  'Enter = keep holding: ')
    if answer == 'z':
        go_to(bus, args.port, args.usb_serial, calibration, poses['zero'], 'zero')
    elif answer == 'r':
        tr.release_torque(bus)
    return 0


# ---------------------------------------------------------------- vision: kinematics (numpy port of kinematics.py)

KINEMATICS = json.loads((ROOT / 'assets/so101_kinematics.json').read_text(encoding='utf-8'))['joints']
TIP = np.array([0.010, 0.0, -0.090])            # fingertip centre in the gripper frame
PAN_AXIS = np.array(KINEMATICS[0]['p0'][:2])     # base-frame xy of the shoulder_pan axis
BALL_Z = 0.0205                                  # ball centre height on the table (40 mm ball)
SIM_BALL = np.array([0.0025, -0.22])             # ball position used in simulation
ARM_LIMITS = np.deg2rad([joint['limits'] for joint in KINEMATICS[:len(ARM)]])
# Fingertips above the ball centre (m). With the gripper vertical the arm reaches at most ~0.10 m
# above the ball (radius 0.12-0.24 m); the wrist camera sits above the fingers and sees further.
HOVER_HEIGHT, SEARCH_HEIGHT, LIFT_HEIGHT = 0.08, 0.10, 0.065
# The sim commands the fingertips to the ball centre, but its successful grasp sagged to ~5.5 mm
# below it (the guided `run` replays that and picks reliably). Commanding the centre on the real
# arm closed the fingers over the top of the ball, so the vision pickup aims 5.5 mm below the
# centre and goes 4 mm lower on each retry, never closer than 8 mm to the table.
PICK_DEPTH_MM = -5.5
PICK_RETRY_STEP_MM = 4.0
MIN_TIP_HEIGHT = 0.008
SIM_SEEDS = {'hover': 0.0, 'pick': 1.5, 'lift': 4.0}           # sim times whose joints seed the IK
SIM_HOVER_GRIPPER = 0.8                                        # rad, open gripper while approaching


class Unreachable(ValueError):
    """A fingertip target has no vertical-gripper solution inside the calibrated joint ranges."""


def _rotation(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _transform(p, q):
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = _rotation(q), p
    return t


_FRAMES = [(_transform(j['p0'], j['q0']), np.linalg.inv(_transform(j['p1'], j['q1']))) for j in KINEMATICS]


def gripper_frame(q):
    """Gripper body pose (4x4, base frame) for the five arm joint angles in radians."""
    t = np.eye(4)
    t[2, 3] = 0.001
    for angle, (before, after) in zip(q[:len(ARM)], _FRAMES):
        c, s = math.cos(angle), math.sin(angle)
        joint = np.eye(4)
        joint[:2, :2] = [[c, -s], [s, c]]
        t = t @ before @ joint @ after
    return t


def tip_position(q):
    frame = gripper_frame(q)
    return frame[:3, :3] @ TIP + frame[:3, 3]


def gripper_axis(pan, pitch):
    """Target direction of the gripper's local +Z (opposite the fingers): vertical for pitch 0,
    tilted so the fingers lean outward along the arm's reach direction by `pitch` radians."""
    return np.r_[-math.sin(pitch) * radial(pan), math.cos(pitch)]


def ik_down(point, seed, pitch=0.0):
    """Five joint angles (rad) placing the fingertips at `point` with wrist_roll = 0 and the
    gripper vertical (pitch 0) or leaning outward by `pitch` radians in the arm's plane.

    wrist_roll is fixed and the tilt is defined relative to shoulder_pan, so the wrist camera
    keeps the same orientation relative to the arm's reach direction anywhere on the table
    (this is what makes the image Jacobian reusable).
    """
    low, high = ARM_LIMITS[:4, 0] + 0.01, ARM_LIMITS[:4, 1] - 0.01

    def residual(x):
        frame = gripper_frame(np.r_[x, 0.0])
        return np.r_[(frame[:3, :3] @ TIP + frame[:3, 3] - point) * 10,
                     (frame[:3, 2] - gripper_axis(x[0], pitch)) * 0.6]

    x = np.clip(np.asarray(seed, dtype=float)[:4], low, high)
    r = residual(x)
    damping = 1e-3
    for _ in range(200):
        jac = np.column_stack([(residual(x + e) - r) / 1e-6 for e in np.eye(4) * 1e-6])
        normal = jac.T @ jac
        step = np.linalg.solve(normal + damping * (np.diag(np.diag(normal)) + 1e-9 * np.eye(4)), -jac.T @ r)
        candidate = np.clip(x + step, low, high)
        trial = residual(candidate)
        if trial @ trial < r @ r:
            x, r, damping = candidate, trial, max(damping * 0.3, 1e-9)
            if np.linalg.norm(step) < 1e-9:
                break
        else:
            damping *= 10
            if damping > 1e8:
                break
    q = np.r_[x, 0.0]
    frame = gripper_frame(q)
    error = np.linalg.norm(frame[:3, :3] @ TIP + frame[:3, 3] - point)
    if error > 0.003 or np.linalg.norm(frame[:3, 2] - gripper_axis(q[0], pitch)) > 0.05:
        raise Unreachable(f'No gripper solution (tilt {math.degrees(pitch):.0f} deg) for {np.round(point, 3)} '
                          f'(error {error * 1000:.1f} mm)')
    return q


def radial(pan):
    """Unit vector (base xy) along which the arm reaches at this shoulder_pan angle."""
    return np.array([-math.sin(pan), -math.cos(pan)])


def tangential(pan):
    return np.array([-math.cos(pan), math.sin(pan)])


def angle_of(xy):
    offset = np.asarray(xy) - PAN_AXIS
    return math.atan2(-offset[0], -offset[1])


def arm_to_raw(q, mapping):
    return {name: int(round(CENTER + mapping['sign'][name] * (math.degrees(angle) + mapping['offset_deg'][name])
                            * TICKS_PER_DEG)) for name, angle in zip(ARM, q)}


# ---------------------------------------------------------------- vision: camera and ball detection

VISION_DIR = HERE / 'vision'
VISION_FILE = VISION_DIR / 'vision_calibration.json'
# OpenCV HSV ranges (H 0-180). Red wraps around H = 0, so it needs two ranges. The orange ball
# measured H 8-10, so 'red' stops at H 4 to keep the ball out of the cup mask.
COLOR_PRESETS = {'orange': [((5, 110, 110), (25, 255, 255))],
                 'white': [((0, 0, 185), (180, 50, 255))],
                 'red': [((0, 120, 70), (4, 255, 255)), ((170, 120, 70), (180, 255, 255))]}
CAL_STEPS = {'hover': 0.015, 'search': 0.03}   # m, test moves used to measure the image Jacobian
SEARCH_RADII = (0.19, 0.14, 0.24)              # m from the pan axis; the sim ball lies at 0.20
SEARCH_HALF_ANGLE = 60.0                       # deg either side of straight ahead
REACH = (0.12, 0.26)                           # m, ball distances where hover, pick and lift all solve
SERVO_TOLERANCE = 0.004                        # m, stop centring when a correction is this small
SERVO_ITERATIONS = 6
GRASP_ATTEMPTS = 3
GRIP_HELD_DEG = 1.5                            # gripper stopped this far above the grip command = ball held
VISION_COUNTDOWN = 0.5
SEARCH_SPEED = 0.5                             # vision moves peak at this fraction of --max-arm-speed
IMAGE_SETTLE = 0.3                             # s to wait after a move before taking pictures


def color_mask(image, color, kernel_size=5):
    """Binary mask of the colour preset, opened and closed to remove speckles and small holes."""
    import cv2
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.zeros(image.shape[:2], np.uint8)
    for low, high in COLOR_PRESETS[color]:
        mask |= cv2.inRange(hsv, np.array(low), np.array(high))
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)


def detect_cup(image, color='red', expected_radius=None):
    """Return (u, v, size) of the largest cup-coloured blob: its centroid and equivalent radius.

    The centroid is not the rim centre, but the cup is located by servoing the camera until
    the cup looks the same as during cup-calibrate, so any consistent feature point works.
    """
    import cv2
    mask = color_mask(image, color, kernel_size=7)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 800:
            continue
        size = math.sqrt(area / math.pi)
        if expected_radius and not 0.5 <= size / expected_radius <= 2.0:
            continue
        if best is None or area > best[3]:
            moments = cv2.moments(contour)
            best = (moments['m10'] / moments['m00'], moments['m01'] / moments['m00'], size, area)
    return None if best is None else best[:3]


def _fit_circle(points):
    """Least-squares circle through 2-D points: (u, v, radius, mean absolute residual)."""
    x, y = points[:, 0].astype(float), points[:, 1].astype(float)
    solution = np.linalg.lstsq(np.column_stack([x, y, np.ones_like(x)]), x * x + y * y, rcond=None)[0]
    u, v = solution[0] / 2, solution[1] / 2
    radius = math.sqrt(max(solution[2] + u * u + v * v, 0.0))
    return u, v, radius, float(np.abs(np.hypot(x - u, y - v) - radius).mean())


def detect_ball(image, color, expected_radius=None):
    """Return (u, v, radius) in pixels of the most convincing ball-coloured circle, or None.

    The circle is fitted to the blob's convex hull (letters printed on the ball leave notches)
    using only hull points away from the image border, so a ball cut off by the edge of the
    picture still gives its true centre and radius.
    """
    import cv2
    height, width = image.shape[:2]
    mask = color_mask(image, color)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    best = None
    for contour in contours:
        hull = cv2.convexHull(contour)
        area = cv2.contourArea(hull)
        if area < 150:
            continue
        # Densify the hull outline, then keep only points that are not on the image border.
        outline = cv2.approxPolyDP(hull, 0.5, True)[:, 0, :]
        dense = np.concatenate([np.linspace(a, b, max(2, int(np.hypot(*(b - a)))), endpoint=False)
                                for a, b in zip(outline, np.roll(outline, -1, axis=0))])
        inner = dense[(dense[:, 0] > 2) & (dense[:, 0] < width - 3) & (dense[:, 1] > 2) & (dense[:, 1] < height - 3)]
        if len(inner) < 20:
            continue
        # Hull edges that bridge printed letters lie inside the circle: trim the worst-fitting
        # points and refit a few times, then judge the fit on the points that agree with it.
        points = inner
        for _ in range(4):
            u, v, radius, _ = _fit_circle(points)
            error = np.abs(np.hypot(inner[:, 0] - u, inner[:, 1] - v) - radius)
            points = inner[error <= np.percentile(error, 70)]
        u, v, radius, _ = _fit_circle(points)
        error = np.abs(np.hypot(inner[:, 0] - u, inner[:, 1] - v) - radius)
        on_circle = inner[error <= max(2.0, 0.03 * radius)]
        # A ball cut by the image edge or by the dark lens-vignette rows has a long straight side,
        # so only a quarter of the outline needs to lie on the circle; the arc coverage check
        # below and the expected radius keep other blobs out.
        if len(on_circle) < max(20, 0.25 * len(inner)) or radius < 6:
            continue
        angles = np.sort(np.arctan2(on_circle[:, 1] - v, on_circle[:, 0] - u))
        coverage = 2 * math.pi - np.max(np.diff(np.r_[angles, angles[0] + 2 * math.pi]))
        if coverage < math.radians(150):
            continue
        if not (-0.5 * radius <= u <= width + 0.5 * radius and -0.5 * radius <= v <= height + 0.5 * radius):
            continue
        if expected_radius and not 0.55 <= radius / expected_radius <= 1.8:
            continue
        score = area * coverage
        if best is None or score > best[3]:
            best = (u, v, radius, score)
    return None if best is None else best[:3]


class Camera:
    """OpenCV wrist camera; every detection image is saved for debugging."""

    def __init__(self, index, width=640, height=480, color='orange', debug_dir=None, cup_color='red'):
        import cv2
        self.cv2, self.color, self.debug_dir, self.count = cv2, color, debug_dir, 0
        self.cup_color = cup_color
        backend = cv2.CAP_AVFOUNDATION if sys.platform == 'darwin' else cv2.CAP_ANY
        self.capture = cv2.VideoCapture(index, backend)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        frame = None
        for _ in range(20):  # cameras often return nothing for the first frames
            ok, frame = self.capture.read()
            if ok:
                break
            time.sleep(0.05)
        if frame is None or not self.capture.isOpened():
            raise RuntimeError(f'Camera {index} gave no image (check --camera and macOS camera permission)')
        self.size = (frame.shape[1], frame.shape[0])

    def frame(self):
        for _ in range(4):  # drop frames buffered while the arm was moving
            self.capture.grab()
        ok, frame = self.capture.read()
        if not ok:
            raise RuntimeError('Camera read failed')
        return frame

    def detect(self, expected_radius=None, tag='view', kind='ball'):
        hits, image = [], None
        for _ in range(3):
            image = self.frame()
            if kind == 'cup':
                hit = detect_cup(image, self.cup_color, expected_radius)
            else:
                hit = detect_ball(image, self.color, expected_radius)
            if hit:
                hits.append(hit)
        result = tuple(float(v) for v in np.median(np.array(hits), axis=0)) if len(hits) >= 2 else None
        self.save(image, result, tag)
        return result

    def save(self, image, hit, tag):
        if self.debug_dir is None:
            return
        self.debug_dir.mkdir(parents=True, exist_ok=True)
        image = image.copy()
        if hit:
            self.cv2.circle(image, (int(hit[0]), int(hit[1])), int(hit[2]), (0, 255, 0), 2)
            self.cv2.drawMarker(image, (int(hit[0]), int(hit[1])), (0, 0, 255), self.cv2.MARKER_CROSS, 12, 2)
        self.count += 1
        self.cv2.imwrite(str(self.debug_dir / f'{self.count:03d}_{tag}.jpg'), image)

    def close(self):
        self.capture.release()


def camera_check(args):
    """Save one annotated frame (and its colour mask) from --camera; the arm is not used."""
    import cv2
    camera = Camera(args.camera, args.width, args.height, args.color)
    try:
        image = camera.frame()
    finally:
        camera.close()
    VISION_DIR.mkdir(parents=True, exist_ok=True)
    for target, color, find in (('ball', args.color, detect_ball), ('cup', args.cup_color, detect_cup)):
        hit = find(image, color)
        if hit:
            cv2.circle(image, (int(hit[0]), int(hit[1])), int(hit[2]), (0, 255, 0), 2)
            cv2.putText(image, target, (int(hit[0]) + 5, int(hit[1]) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0), 2)
        cv2.imwrite(str(VISION_DIR / f'camera_{args.camera}_{target}_mask.png'), color_mask(image, color))
        print(f'Camera {args.camera}: {target} ({color}): '
              f'{"not found" if hit is None else f"u={hit[0]:.0f} v={hit[1]:.0f} r={hit[2]:.0f} px"}')
    VISION_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(VISION_DIR / f'camera_{args.camera}.jpg'), image)
    print(f'{camera.size[0]}x{camera.size[1]} image saved to {VISION_DIR / f"camera_{args.camera}.jpg"} '
          'with the colour masks.')


# ---------------------------------------------------------------- vision: arm moves and localisation

def vision_context(bus, args, closed):
    snapshot = capture(bus, args.port, args.usb_serial)
    calibration = snapshot['calibration']
    problems = check_calibration(calibration)
    if problems:
        raise RuntimeError('Calibration cannot be mapped to the simulator:\n  ' + '\n  '.join(problems))
    mapping = load_mapping(args.mapping)
    times, raw, meta = convert(args.episode, calibration, mapping, closed, args.arm_source)
    q = np.load(args.episode, allow_pickle=False)['q'][:, 0].astype(float)
    _, opened = gripper_anchors(calibration, closed)
    return SimpleNamespace(
        args=args, calibration=calibration, mapping=mapping, closed=int(closed),
        open_raw=int(round(closed + (SIM_HOVER_GRIPPER - SIM_CLOSED) / (SIM_OPEN - SIM_CLOSED) * (opened - closed))),
        recordings=segment_recordings(times, raw, calibration, args.usb_serial, args.port, meta, args.episode),
        poses=named_poses(times, raw, mapping),
        seeds={name: q[round(t * SIM_HZ), :len(ARM)] for name, t in SIM_SEEDS.items()}
        | {'cup': np.radians([0.0, -10.0, 30.0, 40.0, 0.0])}, vision=None)


def seed_towards(seed, xy):
    seed = np.array(seed, dtype=float)
    seed[0] = angle_of(xy)
    return seed


def move_tip(bus, ctx, point, gripper, label, seed='hover', pitch=0.0):
    q = ik_down(point, seed_towards(ctx.seeds[seed], point[:2]), pitch)
    pose = arm_to_raw(q, ctx.mapping) | {GRIPPER: int(gripper)}
    try:
        in_range(pose, ctx.calibration)
    except ValueError as error:
        raise Unreachable(f'{np.round(point, 3)}: {error}') from error
    go_to(bus, ctx.args.port, ctx.args.usb_serial, ctx.calibration, pose, label.replace(' ', '_'),
          countdown=VISION_COUNTDOWN, rate=search_rate(ctx.args))
    time.sleep(IMAGE_SETTLE)  # let vibration and motion blur die out
    return q


def polar_offset(offset, pan):
    """Base-frame xy of a (radial, tangential) offset at this shoulder_pan angle."""
    return offset[0] * radial(pan) + offset[1] * tangential(pan)


def ball_from_view(reference, q, tip_xy, hit):
    """Ball xy from a detection: ball - tip = view offset + J^-1 (pixel - reference pixel)."""
    offset = np.array(reference.get('offset_m', (0.0, 0.0))) + np.linalg.solve(
        np.array(reference['jacobian']), np.array(hit[:2]) - np.array(reference['pixel']))
    return np.asarray(tip_xy) + polar_offset(offset, q[0])


def to_polar(vector, pan):
    return np.array([vector @ radial(pan), vector @ tangential(pan)])


def reference_pose(reference):
    """(fingertip height, gripper pitch, IK seed name, target kind) of a calibrated view.

    Ball views are vertical at a height above the ball centre; the cup view stores an absolute
    fingertip height, a forward pitch and its own IK seed.
    """
    z = reference['tip_z'] if 'tip_z' in reference else BALL_Z + reference['height_m']
    return z, reference.get('pitch_rad', 0.0), reference.get('seed', 'hover'), reference.get('kind', 'ball')


def view_tip(ctx, reference, ball_xy):
    """Fingertip xy from which a target at ball_xy appears near the image centre.

    The camera turns with shoulder_pan, so the offset is expressed at the pan the arm will
    actually have at that tip position (found with IK; a few fixed-point iterations).
    """
    offset = np.array(reference.get('offset_m', (0.0, 0.0)))
    z, pitch, seed, _ = reference_pose(reference)
    tip, pan = np.asarray(ball_xy, dtype=float), angle_of(ball_xy)
    for _ in range(3):
        tip = np.asarray(ball_xy) - polar_offset(offset, pan)
        pan = ik_down(np.r_[tip, z], seed_towards(ctx.seeds[seed], tip), pitch)[0]
    return tip


def reachable(ctx, xy):
    """True if the hover viewing pose and the hover/pick/lift poses for a ball at xy all solve
    inside the calibrated joint ranges."""
    if not REACH[0] <= np.linalg.norm(np.asarray(xy) - PAN_AXIS) <= REACH[1]:
        return False
    try:
        reference = ctx.vision['references']['hover']
        targets = [(view_tip(ctx, reference, xy), reference['height_m'], 'hover')]
        targets += [(np.asarray(xy), height, seed) for height, seed in
                    ((HOVER_HEIGHT, 'hover'), (MIN_TIP_HEIGHT - BALL_Z, 'pick'), (LIFT_HEIGHT, 'lift'))]
        for tip, height, seed in targets:
            q = ik_down(np.r_[tip, BALL_Z + height], seed_towards(ctx.seeds[seed], tip))
            in_range(arm_to_raw(q, ctx.mapping) | {GRIPPER: ctx.open_raw}, ctx.calibration)
    except ValueError:  # Unreachable, or outside the calibrated range
        return False
    return True


def look_from(bus, ctx, camera, level, tip_xy, tag):
    """Move the fingertips to tip_xy for a calibrated view (a ball level name or a reference dict)
    and return the target's estimated base-frame xy, or None if it is not seen."""
    reference = ctx.vision['references'][level] if isinstance(level, str) else level
    z, pitch, seed, kind = reference_pose(reference)
    name = level if isinstance(level, str) else kind
    q = move_tip(bus, ctx, np.r_[tip_xy, z], ctx.open_raw, f'{name} view', seed=seed, pitch=pitch)
    hit = camera.detect(expected_radius=reference['radius_px'], tag=tag, kind=kind)
    return None if hit is None else ball_from_view(reference, q, tip_xy, hit)


def look(bus, ctx, camera, level, ball_xy, tag):
    """Look at an estimated target position from the calibrated viewing offset; return a new estimate."""
    reference = ctx.vision['references'][level] if isinstance(level, str) else level
    return look_from(bus, ctx, camera, level, view_tip(ctx, reference, ball_xy), tag)


def search_table(bus, ctx, camera, hint=None):
    """Sweep the table at search height; return a first ball estimate (base xy) or None."""
    reference = ctx.vision['references']['search']
    jacobian = np.array(reference['jacobian'])
    footprint = min(camera.size) / np.linalg.norm(jacobian, axis=0).max()  # metres seen across the image
    views = [] if hint is None else [view_tip(ctx, reference, hint)]
    for row, radius in enumerate(SEARCH_RADII):
        step = float(np.clip(math.degrees(0.7 * footprint / radius), 8.0, 30.0))
        angles = np.arange(-SEARCH_HALF_ANGLE, SEARCH_HALF_ANGLE + 1e-6, step)
        for angle in (angles if row % 2 == 0 else angles[::-1]):
            views.append(PAN_AXIS + radius * radial(math.radians(angle)))
    avoid = getattr(ctx, 'avoid', None)
    if avoid is not None:  # keep the low, vertical ball views away from the cup
        views = [xy for xy in views if np.linalg.norm(np.asarray(xy) - avoid) >= CUP_KEEP_OUT]
    print(f'Searching the table: {len(views)} views, about {footprint * 100:.0f} cm across each.', flush=True)
    for index, xy in enumerate(views, start=1):
        try:
            estimate = look_from(bus, ctx, camera, 'search', xy, f'search_{index:02d}')
        except Unreachable as error:  # view not reachable with a vertical gripper
            print(f'Skipping view {index}: {error}', flush=True)
            continue
        if estimate is None:
            continue
        if reachable(ctx, estimate):
            print(f'Ball seen in view {index}.', flush=True)
            return estimate
        print(f'Ball seen in view {index} at {np.linalg.norm(estimate - PAN_AXIS) * 100:.1f} cm from the base '
              f'axis, outside the reachable area; continuing the search.', flush=True)
    return None


def center_over_ball(bus, ctx, camera, estimate):
    """Refine from search height, then re-look from hover height until corrections are small.

    Returns (estimate or None, last estimate); the last estimate seeds the next search.
    """
    moved = math.inf
    for index in range(2 + SERVO_ITERATIONS):
        level = 'search' if index < 2 else 'hover'
        try:
            new = look(bus, ctx, camera, level, estimate, f'{level}_{index}')
        except Unreachable:
            if level == 'search':
                continue  # the wider view is out of reach near the workspace edge; go closer
            return None, estimate
        if new is None:
            return None, estimate
        moved, estimate = np.linalg.norm(new - estimate), new
        print(f'{level} look {index + 1}: correction {moved * 1000:.1f} mm', flush=True)
        if not reachable(ctx, estimate):
            return None, estimate
        if level == 'hover' and moved < SERVO_TOLERANCE:
            return estimate, estimate
    return (estimate if moved < 2 * SERVO_TOLERANCE else None), estimate


def pick_height(depth_mm, attempt):
    """Fingertip height relative to the ball centre (m) for this grasp attempt (1-based)."""
    height = (depth_mm - (attempt - 1) * PICK_RETRY_STEP_MM) / 1000
    return max(height, MIN_TIP_HEIGHT - BALL_Z)


def grasp(bus, ctx, ball_xy, depth=PICK_DEPTH_MM / 1000):
    """Sim-style pickup at ball_xy (hover -> descend -> close -> lift). Returns True if the ball is held.

    `depth` is the fingertip height relative to the ball centre at the moment the gripper closes.
    """
    print(f'Fingertips will close {depth * 1000:+.1f} mm from the ball centre '
          f'({(BALL_Z + depth) * 1000:.1f} mm above the table).', flush=True)
    hover, pick, lift = (ik_down(np.r_[ball_xy, BALL_Z + height], seed_towards(ctx.seeds[seed], ball_xy))
                         for height, seed in ((HOVER_HEIGHT, 'hover'), (depth, 'pick'), (LIFT_HEIGHT, 'lift')))
    rows = [arm_to_raw(hover, ctx.mapping) | {GRIPPER: ctx.open_raw}]

    def segment(seconds, q_from, q_to, g_from, g_to):
        count = round(seconds * SIM_HZ)
        for k in range(1, count + 1):
            blend = (k / count) ** 2 * (3 - 2 * k / count)
            rows.append(arm_to_raw(q_from + blend * (q_to - q_from), ctx.mapping) |
                        {GRIPPER: int(round(g_from + blend * (g_to - g_from)))})

    segment(1.0, hover, pick, ctx.open_raw, ctx.open_raw)     # descend around the ball
    segment(0.8, pick, pick, ctx.open_raw, ctx.closed)        # close
    segment(0.5, pick, pick, ctx.closed, ctx.closed)          # settle the grip
    segment(1.0, pick, lift, ctx.closed, ctx.closed)          # lift
    segment(0.5, lift, lift, ctx.closed, ctx.closed)
    recording = {'format': 'so101-teach-v1', 'source': 'vision', 'segment': 'vision_pickup',
                 'port': ctx.args.port, 'usb_serial': ctx.args.usb_serial, 'calibration': ctx.calibration,
                 'joints': list(JOINTS), 't': [round(i / SIM_HZ, 4) for i in range(len(rows))],
                 'positions': [[row[name] for name in JOINTS] for row in rows]}
    play_segment(bus, ctx.args.port, ctx.args.usb_serial, recording, ctx.args.pickup_speed,
                 ctx.args.max_arm_speed, countdown=VISION_COUNTDOWN)
    return ball_held(bus, ctx)


def ball_held(bus, ctx):
    time.sleep(0.3)
    grip = read_individually(bus, 'Present_Position')[GRIPPER]
    gap = (grip - ctx.closed) * DEG_PER_TICK
    print(f'Gripper stopped {gap:.1f} deg short of its grip command ({"ball held" if gap >= GRIP_HELD_DEG else "empty"}).',
          flush=True)
    return gap >= GRIP_HELD_DEG


def measure_jacobian(bus, ctx, camera, center, pan, level, step, expected_radius, pitch=0.0, kind='ball',
                     seed='hover'):
    """2x2 image Jacobian (pixels per metre of target-minus-tip offset, radial/tangential columns),
    from +/- test moves of the fingertips around `center` at a fixed gripper pitch. The move is
    halved if the target leaves the image or the test position is out of reach."""
    columns = []
    for axis, direction in (('radial', radial(pan)), ('tangential', tangential(pan))):
        for size in (step, step / 2, step / 4):
            seen, problem = [], None
            for sign in (1, -1):
                try:
                    move_tip(bus, ctx, center + np.r_[sign * size * direction, 0.0], ctx.open_raw,
                             f'{level} {axis} {sign:+d}', seed=seed, pitch=pitch)
                except Unreachable:
                    problem = 'is out of reach'
                    break
                other = camera.detect(expected_radius=expected_radius, tag=f'{level}_{axis}_{sign:+d}', kind=kind)
                if other is None:
                    problem = f'moved the {kind} out of the image'
                    break
                seen.append(np.array(other[:2]))
            if len(seen) == 2:
                break
            print(f'The {level} {axis} test move of {size * 1000:.0f} mm {problem}; trying smaller.', flush=True)
        else:
            raise RuntimeError(f'Even a {size * 1000:.0f} mm {level} {axis} test move {problem}')
        columns.append((seen[0] - seen[1]) / (-2 * size))  # moving the tip +d moves the ball offset by -d
    jacobian = np.column_stack(columns)
    singular = np.linalg.svd(jacobian, compute_uv=False)
    if singular.min() < 100 or singular.max() / singular.min() > 15:
        raise RuntimeError(f'{level}: image barely responds to arm motion (Jacobian {jacobian.round(0).tolist()})')
    return jacobian


def vision_calibrate(bus, args, ask=input, camera=None):
    """One-time setup: measure how the ball moves in the wrist image when the arm moves.

    The ball is placed once at the simulated ball position under the gripper. The arm then
    makes small radial/tangential moves at hover and search height; the resulting 2x2 image
    Jacobians replace any camera intrinsics or camera-mount measurements.
    """
    if args.camera is None or args.grip_closed_raw is None:
        raise ValueError('vision-calibrate needs --camera and --grip-closed-raw')
    ctx = vision_context(bus, args, args.grip_closed_raw)
    own_camera = camera is None
    if own_camera:
        camera = Camera(args.camera, args.width, args.height, args.color, VISION_DIR / f'debug_calibrate_{stamp()}')
    try:
        move_tip(bus, ctx, np.r_[SIM_BALL, BALL_Z + HOVER_HEIGHT], ctx.open_raw, 'calibration hover')
        ask('\nPlace the ball on the table directly under the fingertips, centred between the open fingers. '
            'Do not touch it until calibration ends. Press Enter...')
        references = {}
        centre_pixel = np.array(camera.size, dtype=float) / 2
        for level in ('hover', 'search'):
            height, step = (HOVER_HEIGHT if level == 'hover' else SEARCH_HEIGHT), CAL_STEPS[level]
            above = np.r_[SIM_BALL, BALL_Z + height]
            q0 = move_tip(bus, ctx, above, ctx.open_raw, f'{level} reference')
            hit = camera.detect(tag=f'{level}_reference')
            if hit is None:
                raise RuntimeError(f'Ball not visible at the {level} reference; check --camera, --color and '
                                   f'lighting (images in {camera.debug_dir})')
            # 1. Rough Jacobian with small moves around "directly above" (the ball may sit near the
            #    image edge there), 2. move so the ball sits near the image centre, 3. measure the
            #    Jacobian properly from that viewing offset.
            rough = measure_jacobian(bus, ctx, camera, above, q0[0], level, step / 2, hit[2])
            offset = np.linalg.solve(rough, centre_pixel - np.array(hit[:2]))
            if np.linalg.norm(offset) > 0.05:
                offset *= 0.05 / np.linalg.norm(offset)
            view = np.r_[SIM_BALL - polar_offset(offset, q0[0]), BALL_Z + height]
            q_view = move_tip(bus, ctx, view, ctx.open_raw, f'{level} view')
            seen = camera.detect(expected_radius=hit[2], tag=f'{level}_view')
            if seen is None:
                raise RuntimeError(f'Ball not visible from the {level} viewing offset {np.round(offset * 100, 1)} cm')
            # Express everything in the camera's frame at the viewing pose (it turns with shoulder_pan).
            offset = to_polar(SIM_BALL - view[:2], q_view[0])
            jacobian = measure_jacobian(bus, ctx, camera, view, q_view[0], level, step, seen[2])
            references[level] = {'pixel': list(seen[:2]), 'radius_px': seen[2], 'offset_m': offset.tolist(),
                                 'jacobian': jacobian.tolist(), 'height_m': height, 'step_m': step}
            print(f'{level}: viewing offset radial {offset[0] * 100:+.1f} cm, tangential {offset[1] * 100:+.1f} cm; '
                  f'ball at pixel ({seen[0]:.0f}, {seen[1]:.0f}), r={seen[2]:.0f}px; '
                  f'Jacobian {jacobian.round(0).tolist()} px/m', flush=True)
        move_tip(bus, ctx, np.r_[SIM_BALL, BALL_Z + HOVER_HEIGHT], ctx.open_raw, 'calibration hover')
    finally:
        if own_camera:
            camera.close()
    data = {'created_utc': datetime.now(timezone.utc).isoformat(), 'camera': args.camera, 'width': args.width,
            'height': args.height, 'color': args.color, 'grip_closed_raw': int(args.grip_closed_raw),
            'calibration': ctx.calibration, 'mapping': ctx.mapping, 'references': references}
    VISION_DIR.mkdir(parents=True, exist_ok=True)
    (VISION_DIR / f'vision_calibration_{stamp()}.json').write_text(json.dumps(data, indent=2), encoding='utf-8')
    VISION_FILE.write_text(json.dumps(data, indent=2), encoding='utf-8')
    print(f'Vision calibration saved to {VISION_FILE}')
    return data


def vision_session(bus, args, vision=None):
    """Context for vision commands: loads vision_calibration.json and checks it still matches."""
    if vision is None:
        if not VISION_FILE.exists():
            raise RuntimeError('No vision calibration; run: python sim_deploy.py vision-calibrate --camera N '
                               '--grip-closed-raw G')
        vision = json.loads(VISION_FILE.read_text(encoding='utf-8'))
    ctx = vision_context(bus, args, vision['grip_closed_raw'])
    ctx.vision = vision
    if vision['calibration'] != ctx.calibration or vision['mapping'] != ctx.mapping:
        raise RuntimeError('Motor calibration or joint mapping changed since vision-calibrate; calibrate again')
    return ctx


def raw_to_q(raw, mapping):
    """Inverse of arm_to_raw: five arm joint angles (rad) from raw encoder ticks."""
    return np.array([math.radians(mapping['sign'][name] * (raw[name] - CENTER) / TICKS_PER_DEG
                                  - mapping['offset_deg'][name]) for name in ARM])


def grasp_target(ctx, estimate, attempt):
    """Fingertip xy and height (relative to the ball centre) for this grasp attempt.

    With a taught grasp (grasp-calibrate) the taught offset from the vision estimate is applied;
    --pick-depth-mm, when given, overrides the depth. Each retry goes PICK_RETRY_STEP_MM lower.
    """
    taught = ctx.vision.get('grasp')
    target = np.asarray(estimate, dtype=float)
    depth_mm = PICK_DEPTH_MM
    if taught:
        target = target + polar_offset(taught['offset_m'], angle_of(estimate))
        depth_mm = taught['depth_m'] * 1000
    if getattr(ctx.args, 'pick_depth_mm', None) is not None:
        depth_mm = ctx.args.pick_depth_mm
    return target, pick_height(depth_mm, attempt)


def grasp_calibrate(bus, args, ask=input, camera=None):
    """One-time: teach where the fingertips must be, relative to the vision estimate, to grasp the ball.

    The arm finds the ball and hovers over it; torque is switched off and the operator guides the
    OPEN fingers down around the ball's middle. The difference between that fingertip position and
    the vision estimate (radial/tangential offset and height) absorbs vision, calibration and
    gripper-tilt errors together, and is saved in vision_calibration.json under "grasp".
    """
    ctx = vision_session(bus, args)
    own_camera = camera is None
    if own_camera:
        vision = ctx.vision
        camera = Camera(vision['camera'], vision['width'], vision['height'], vision['color'],
                        VISION_DIR / f'debug_grasp_{stamp()}')
    try:
        ask('\nPlace the ball on the table about 15-22 cm in front of the robot base. Press Enter...')
        estimate = search_table(bus, ctx, camera)
        if estimate is not None:
            estimate, _ = center_over_ball(bus, ctx, camera, estimate)
        if estimate is None:
            raise RuntimeError('Could not locate the ball; check its placement and the debug images')
        print(f'Vision estimate: x={estimate[0]:.3f} m, y={estimate[1]:.3f} m', flush=True)
        move_tip(bus, ctx, np.r_[estimate, BALL_Z + HOVER_HEIGHT], ctx.open_raw, 'grasp teach hover')
    finally:
        if own_camera:
            camera.close()

    ask('\nHold the arm with your hand: torque will switch OFF when you press Enter...')
    tr.release_torque(bus, confirm=False)
    ask('Without moving the ball, guide the OPEN fingertips down so they sit on both sides of the ball at '
        'its middle (where they should close). Keep the gripper vertical, hold still and press Enter...')
    present = read_individually(bus, 'Present_Position')
    for name in JOINTS:  # hold here: goal = pose, then torque on
        write_joint(bus, 'Goal_Position', name, present[name])
    for name in JOINTS:
        write_joint(bus, 'Torque_Enable', name, 1)
    if set(read_individually(bus, 'Torque_Enable').values()) != {1}:
        raise RuntimeError('Torque did not switch back on; support the arm')
    print('Torque is ON again and holding; you can let go.', flush=True)

    q = raw_to_q(present, ctx.mapping)
    frame = gripper_frame(q)
    tip = frame[:3, :3] @ TIP + frame[:3, 3]
    offset = to_polar(tip[:2] - estimate, q[0])
    depth = tip[2] - BALL_Z
    tilt = math.degrees(math.acos(min(1.0, frame[2, 2])))
    print(f'Taught grasp: offset radial {offset[0] * 1000:+.1f} mm, tangential {offset[1] * 1000:+.1f} mm, '
          f'fingertips {depth * 1000:+.1f} mm from the ball centre (model), gripper tilt {tilt:.1f} deg.', flush=True)
    if np.linalg.norm(offset) > 0.04 or not -0.03 < depth < 0.03:
        raise RuntimeError('Taught grasp is more than 4 cm (or 3 cm in height) from the vision estimate; '
                           'nothing saved. Check that the ball did not move, then try again.')

    vision = dict(ctx.vision)
    vision['grasp'] = {'created_utc': datetime.now(timezone.utc).isoformat(), 'offset_m': offset.tolist(),
                       'depth_m': float(depth), 'ball_estimate': estimate.tolist(), 'tip': tip.tolist(),
                       'tilt_deg': tilt}
    VISION_DIR.mkdir(parents=True, exist_ok=True)
    (VISION_DIR / f'vision_calibration_{stamp()}.json').write_text(json.dumps(vision, indent=2), encoding='utf-8')
    VISION_FILE.write_text(json.dumps(vision, indent=2), encoding='utf-8')
    print(f'Saved the taught grasp to {VISION_FILE}', flush=True)

    ctx.vision = vision
    move_tip(bus, ctx, np.r_[tip[:2], BALL_Z + HOVER_HEIGHT], ctx.open_raw, 'grasp teach up')
    return vision


# ---------------------------------------------------------------- vision: cup localisation

# The cup (red, rim ~9 cm, 12 cm tall) is too tall to look at with a vertical gripper (the
# fingertips reach at most ~12 cm above the table), so it is viewed from a raised pose with the
# gripper leaning forward. A fixed lean keeps the image Jacobian trick valid.
CUP_VIEW_TIP_Z = 0.22               # m, fingertip height of the cup view
CUP_VIEW_PITCHES = (45.0, 60.0, 30.0)  # deg forward lean, tried in this order by cup-calibrate
CUP_START_BACK = (0.10, 0.14, 0.06)    # m, first fingertip positions behind the cup, tried in order
CUP_STEP = 0.02                     # m, calibration test move
CUP_TOLERANCE = 0.005               # m, stop refining when a correction is this small
CUP_ITERATIONS = 8
CUP_SEARCH_DISTANCES = (0.20, 0.26)  # m, cup distances the sweep looks at (the throw reaches ~8-28 cm)
# Sweep sectors in shoulder_pan degrees (+ right, - left). The kept Kobe throw can only land from
# ~72 deg left round the back to ~94 deg right, and the camera can only look where shoulder_pan
# can point (-112..104 deg), so 'throwable' covers both sides of the robot.
CUP_SEARCH_SECTORS = {'throwable': ((-110.0, -65.0), (85.0, 102.0)), 'front': ((-70.0, 70.0),)}
CUP_KEEP_OUT = 0.12                 # m: ball-search views and pickups stay this far from the cup


def cup_camera(ctx, args):
    vision = ctx.vision
    return Camera(vision['camera'], vision['width'], vision['height'], vision['color'],
                  VISION_DIR / f'debug_cup_{stamp()}', cup_color=getattr(args, 'cup_color', 'red'))


def describe_direction(xy):
    """Distance from the base rotation axis and direction, seen from behind the robot."""
    distance, angle = np.linalg.norm(np.asarray(xy) - PAN_AXIS), math.degrees(angle_of(xy))
    side = 'straight ahead' if abs(angle) < 0.5 else f'{abs(angle):.1f} deg to the {"right" if angle > 0 else "left"}'
    return f'{distance * 100:.1f} cm from the base rotation axis, {side} (shoulder_pan {angle:+.1f} deg)'


def cup_calibrate(bus, args, ask=input, camera=None):
    """One-time: with the red cup placed straight ahead at a measured distance, find a forward-leaning
    view of it and measure the image Jacobian there. Saved in vision_calibration.json under "cup"."""
    ctx = vision_session(bus, args)
    own_camera = camera is None
    if own_camera:
        camera = cup_camera(ctx, args)
    try:
        go_to(bus, args.port, args.usb_serial, ctx.calibration, ctx.poses['zero'], 'zero',
              countdown=VISION_COUNTDOWN, rate=search_rate(args))
        answer = ask('\nThe arm now points straight ahead. Put the red cup on the table in that direction and '
                     'type the distance from the base rotation axis to the cup centre, in cm (e.g. 30): ')
        distance = float(answer) / 100
        if not 0.15 <= distance <= 0.45:
            raise ValueError('Cup distance must be between 15 and 45 cm')
        cup = PAN_AXIS + distance * radial(0.0)

        found = None
        for pitch in np.radians(CUP_VIEW_PITCHES):
            for back in CUP_START_BACK:
                tip = cup - back * radial(0.0)
                try:
                    q0 = move_tip(bus, ctx, np.r_[tip, CUP_VIEW_TIP_Z], ctx.open_raw, 'cup look', seed='cup',
                                  pitch=pitch)
                except Unreachable:
                    continue
                hit = camera.detect(tag='cup_look', kind='cup')
                if hit is not None:
                    found = pitch, tip, q0, hit
                    break
            if found:
                break
        if found is None:
            raise RuntimeError('The cup was not seen from any trial view; check --cup-color, lighting and the debug '
                               f'images in {camera.debug_dir}')
        pitch, tip, q0, hit = found
        print(f'Cup seen with the gripper leaning {math.degrees(pitch):.0f} deg; measuring the view.', flush=True)

        # Rough Jacobian, then move so the cup sits near the image centre, then measure properly.
        rough = measure_jacobian(bus, ctx, camera, np.r_[tip, CUP_VIEW_TIP_Z], q0[0], 'cup', CUP_STEP / 2, hit[2],
                                 pitch=pitch, kind='cup', seed='cup')
        offset = to_polar(cup - tip, q0[0]) + np.linalg.solve(rough, np.array(camera.size) / 2 - np.array(hit[:2]))
        view = cup - polar_offset(offset, q0[0])
        q_view = move_tip(bus, ctx, np.r_[view, CUP_VIEW_TIP_Z], ctx.open_raw, 'cup view', seed='cup', pitch=pitch)
        seen = camera.detect(expected_radius=hit[2], tag='cup_view', kind='cup')
        if seen is None:
            raise RuntimeError('Lost the cup when centring it in the image')
        jacobian = measure_jacobian(bus, ctx, camera, np.r_[view, CUP_VIEW_TIP_Z], q_view[0], 'cup', CUP_STEP,
                                    seen[2], pitch=pitch, kind='cup', seed='cup')
    finally:
        if own_camera:
            camera.close()

    vision = dict(ctx.vision)
    vision['cup'] = {'kind': 'cup', 'created_utc': datetime.now(timezone.utc).isoformat(),
                     'cup_color': getattr(args, 'cup_color', 'red'), 'pixel': list(seen[:2]), 'radius_px': seen[2],
                     'offset_m': to_polar(cup - view, q_view[0]).tolist(), 'jacobian': jacobian.tolist(),
                     'tip_z': CUP_VIEW_TIP_Z, 'pitch_rad': float(pitch), 'seed': 'cup', 'step_m': CUP_STEP,
                     'reference_xy': cup.tolist()}
    VISION_DIR.mkdir(parents=True, exist_ok=True)
    (VISION_DIR / f'vision_calibration_{stamp()}.json').write_text(json.dumps(vision, indent=2), encoding='utf-8')
    VISION_FILE.write_text(json.dumps(vision, indent=2), encoding='utf-8')
    print(f'Cup view calibrated: lean {math.degrees(pitch):.0f} deg, viewing offset '
          f'{np.round(np.array(vision["cup"]["offset_m"]) * 100, 1).tolist()} cm, cup at pixel '
          f'({seen[0]:.0f}, {seen[1]:.0f}), Jacobian {jacobian.round(0).tolist()} px/m. Saved to {VISION_FILE}', flush=True)
    return vision


def find_cup(bus, ctx, camera, sectors=None):
    """Sweep the table for the red cup, then refine; return its base-frame xy or None.

    `sectors` lists (from, to) shoulder_pan angles in degrees (+ right, - left); the default is
    the throwable area of the kept Kobe throw.
    """
    reference = ctx.vision.get('cup')
    if reference is None:
        raise RuntimeError('No cup calibration; run: python sim_deploy.py cup-calibrate')
    footprint = min(camera.size) / np.linalg.norm(np.array(reference['jacobian']), axis=0).max()
    ahead = reference['offset_m'][0]  # the view looks this far beyond the fingertips
    views = []
    for row, distance in enumerate(CUP_SEARCH_DISTANCES):
        step = math.degrees(0.7 * footprint / distance)
        angles = np.concatenate([np.linspace(start, stop, max(1, math.ceil((stop - start) / step)) + 1)
                                 for start, stop in (sectors or CUP_SEARCH_SECTORS['throwable'])])
        views += [PAN_AXIS + (distance - ahead) * radial(math.radians(a))
                  for a in (angles if row % 2 == 0 else angles[::-1])]
    print(f'Searching for the cup: {len(views)} views.', flush=True)
    estimate, reached = None, 0
    for index, tip in enumerate(views, start=1):
        try:
            estimate = look_from(bus, ctx, camera, reference, tip, f'cup_search_{index:02d}')
        except Unreachable:
            continue
        reached += 1
        if estimate is not None:
            print(f'Cup seen in view {index}.', flush=True)
            break
    if estimate is None:
        if reached == 0:
            print(f'No search view was reachable: the calibrated cup view looks {ahead * 100:.0f} cm beyond the '
                  'fingertips. Re-run cup-calibrate with the cup about 25 cm away.', flush=True)
        else:
            print('No cup found.', flush=True)
        return None
    for index in range(CUP_ITERATIONS):
        try:
            new = look(bus, ctx, camera, reference, estimate, f'cup_refine_{index}')
        except Unreachable:
            print('The refined cup view is out of reach; keeping the current estimate.', flush=True)
            break
        if new is None:
            print('Lost the cup while refining; keeping the last estimate.', flush=True)
            break
        moved, estimate = np.linalg.norm(new - estimate), new
        print(f'cup look {index + 1}: correction {moved * 1000:.1f} mm', flush=True)
        if moved < CUP_TOLERANCE:
            break
    print(f'Cup: {describe_direction(estimate)}', flush=True)
    return estimate


# ---------------------------------------------------------------- aiming the kept Kobe throw at the cup

# The swing is rotated about the base axis (a constant shoulder_pan offset), which rotates the
# whole arm and therefore the landing point by the same angle. Distance is set by the swing speed.
# Landing is predicted from the simulated ball state at the moment it left the gripper, with the
# velocity scaled by the swing speed (replay is the same joint path at a different rate).
THROW_RIM_Z = 0.12            # m, cup rim height: the ball centre must cross it inside the rim
SIM_FLIGHT_START = 7.7333     # s, when the simulated ball left the gripper (kobe_throw best.json)
AIM_SPEED_RANGE = (0.3, 0.7)  # swing speeds the aim may choose (also limited by --throw-max-arm-speed)
PAN_MARGIN_DEG = 2.0


def sim_release(episode):
    data = np.load(episode, allow_pickle=False)
    index = round(SIM_FLIGHT_START * SIM_HZ)
    return data['ball'][index, 0].astype(float), data['ball_velocity'][index, 0].astype(float)


def rotate_about_axis(xy, degrees):
    """Rotate a base-frame point about the shoulder_pan axis, in the shoulder_pan sense (+ right)."""
    offset = np.asarray(xy) - PAN_AXIS
    return PAN_AXIS + np.linalg.norm(offset) * radial(angle_of(xy) + math.radians(degrees))


def predict_landing(release, speed, delta_deg=0.0, rim_z=THROW_RIM_Z):
    """(xy where the ball centre comes down through rim height, entry angle below horizontal in deg)."""
    position, velocity = release[0], release[1] * speed
    a, b, c = -4.905, velocity[2], position[2] - rim_z
    flight = (-b - math.sqrt(b * b - 4 * a * c)) / (2 * a)
    xy = position[:2] + velocity[:2] * flight
    entry = math.degrees(math.atan2(-(velocity[2] - 9.81 * flight), np.linalg.norm(velocity[:2])))
    return rotate_about_axis(xy, delta_deg), entry


def segment_pan_degrees(ctx, name):
    pan = np.array([row[JOINTS.index('shoulder_pan')] for row in ctx.recordings[name]['positions']])
    return ctx.mapping['sign']['shoulder_pan'] * (pan - CENTER) / TICKS_PER_DEG - ctx.mapping['offset_deg']['shoulder_pan']


def aim_throw(ctx, cup_xy, args):
    """Swing speed and shoulder_pan rotation that put the predicted landing on the cup."""
    release = sim_release(args.episode)
    target = rotate_about_axis(cup_xy, getattr(args, 'aim_angle_offset_deg', 0.0))
    distance = np.linalg.norm(target - PAN_AXIS) + getattr(args, 'aim_distance_offset_cm', 0.0) / 100
    _, cap = segment_speed(args, 'swing')
    fastest = tr.make_plan(ctx.recordings['swing'], AIM_SPEED_RANGE[0], cap, verbose=False,
                           enforce_speed=False)['max_factor']
    low, high = AIM_SPEED_RANGE[0], min(AIM_SPEED_RANGE[1], math.floor(fastest * 100) / 100)

    def reach(speed):
        return np.linalg.norm(predict_landing(release, speed)[0] - PAN_AXIS)

    problems = []
    if not reach(low) <= distance <= reach(high):
        problems.append(f'the cup is {distance * 100:.1f} cm from the base axis but the throw reaches '
                        f'{reach(low) * 100:.1f}-{reach(high) * 100:.1f} cm (swing speed {low:.2f}-{high:.2f} under '
                        f'{cap:g} deg/s)')
    wanted_distance = min(max(distance, reach(low)), reach(high))  # still check the direction
    for _ in range(50):  # the landing distance grows monotonically with the swing speed
        middle = (low + high) / 2
        low, high = (middle, high) if reach(middle) < wanted_distance else (low, middle)
    speed = round((low + high) / 2, 4)

    landing_angle = math.degrees(angle_of(predict_landing(release, speed)[0]))
    wanted = math.degrees(angle_of(target)) - landing_angle
    pan = segment_pan_degrees(ctx, 'swing')
    limits = [(ctx.calibration['shoulder_pan'][key] - CENTER) / TICKS_PER_DEG for key in ('range_min', 'range_max')]
    choices = [wanted + turn for turn in (-360.0, 0.0, 360.0)
               if limits[0] + PAN_MARGIN_DEG <= pan.min() + wanted + turn
               and pan.max() + wanted + turn <= limits[1] - PAN_MARGIN_DEG]
    if not choices:
        most_left = landing_angle + limits[1] - PAN_MARGIN_DEG - pan.max()   # largest allowed rotation
        most_right = landing_angle + limits[0] + PAN_MARGIN_DEG - pan.min() + 360  # smallest, wrapped
        problems.insert(0, f'the cup is {describe_direction(cup_xy)}, but the kept throw only lands from '
                           f'{abs(most_left):.0f} deg left, round the back, to {most_right:.0f} deg right '
                           f'(shoulder_pan must stay within {limits[0]:.0f}..{limits[1]:.0f} deg)')
    if problems:
        raise RuntimeError('Cannot aim at the cup: ' + '; and '.join(problems) + '. Move the cup.')
    delta = min(choices, key=abs)
    landing, entry = predict_landing(release, speed, delta)
    return {'speed': speed, 'delta_deg': delta, 'landing': landing, 'entry_deg': entry, 'cup': np.asarray(cup_xy)}


def rotated_segments(ctx, delta_deg):
    """prepare and swing with shoulder_pan offset: the swing by delta, the prepare blending from 0 to delta."""
    index = JOINTS.index('shoulder_pan')
    ticks = ctx.mapping['sign']['shoulder_pan'] * delta_deg * TICKS_PER_DEG
    segments = {}
    for name in ('prepare', 'swing'):
        recording = json.loads(json.dumps(ctx.recordings[name]))
        rows = recording['positions']
        for k, row in enumerate(rows):
            u = k / (len(rows) - 1) if name == 'prepare' else 1.0
            row[index] = int(round(row[index] + u * u * (3 - 2 * u) * ticks))
        segments[name] = recording
    return segments


def autonomous_pick_and_throw(bus, args, vision=None, camera=None):
    """Find the ping-pong ball with the wrist camera, pick it up and throw it, with no operator input.

    Sequence: sweep the table at search height -> refine the estimate -> centre the gripper over
    the ball at hover height (visual servoing) -> sim-style pickup -> check the grip (retry up to
    GRASP_ATTEMPTS times) -> sim 'prepare' and 'swing' segments -> park at the zero pose.
    Every motion uses teach_replay's checked replay; any fault holds the arm and stops.
    Returns 0 on a throw, 2 if the ball could not be found or picked up.
    """
    ctx = vision_session(bus, args, vision)
    vision = ctx.vision  # loaded from vision_calibration.json when not passed in
    if vision.get('grasp') is None:
        print('Note: no taught grasp (python sim_deploy.py grasp-calibrate); using the default pick depth.', flush=True)
    aim_cup = getattr(args, 'aim_cup', False)
    segments, swing_speed = ctx.recordings, args.swing_speed
    for name in ('prepare', 'swing'):
        tr.make_plan(ctx.recordings[name], *segment_speed(args, name), verbose=False)  # reject bad speeds early
    own_camera = camera is None
    if own_camera:
        camera = Camera(vision['camera'], vision['width'], vision['height'], vision['color'],
                        VISION_DIR / f'debug_run_{stamp()}', cup_color=getattr(args, 'cup_color', 'red'))
    try:
        if aim_cup:
            print('\n=== find the cup ===', flush=True)
            cup = find_cup(bus, ctx, camera, CUP_SEARCH_SECTORS[getattr(args, 'cup_search', 'throwable')])
            if cup is None:
                go_to(bus, args.port, args.usb_serial, ctx.calibration, ctx.poses['zero'], 'zero',
                      countdown=VISION_COUNTDOWN, rate=search_rate(args))
                return 2
            aim = aim_throw(ctx, cup, args)
            segments, swing_speed = rotated_segments(ctx, aim['delta_deg']), aim['speed']
            for name, speed in (('prepare', segment_speed(args, 'prepare')[0]), ('swing', swing_speed)):
                tr.make_plan(segments[name], speed, segment_speed(args, name)[1], verbose=False)
            print(f'Aim: rotate the throw by {aim["delta_deg"]:+.1f} deg, swing speed {swing_speed:.2f}; predicted '
                  f'landing {describe_direction(aim["landing"])}, entering at {aim["entry_deg"]:.0f} deg.', flush=True)
            ctx.avoid = cup

        hint, held = None, False
        for attempt in range(1, GRASP_ATTEMPTS + 1):
            print(f'\n=== attempt {attempt}/{GRASP_ATTEMPTS}: find the ball ===', flush=True)
            estimate = search_table(bus, ctx, camera, hint)
            if estimate is None:
                break
            estimate, last = center_over_ball(bus, ctx, camera, estimate)
            if estimate is None:
                print('Lost the ball while centring; searching again.', flush=True)
                hint = last
                continue
            print(f'Ball at x={estimate[0]:.3f} m, y={estimate[1]:.3f} m '
                  f'({np.linalg.norm(estimate - PAN_AXIS) * 100:.1f} cm from the base axis). Picking up.', flush=True)
            if getattr(ctx, 'avoid', None) is not None and np.linalg.norm(estimate - ctx.avoid) < CUP_KEEP_OUT:
                print('The ball is too close to the cup to pick up safely; move it away. Parking.', flush=True)
                break
            target, depth = grasp_target(ctx, estimate, attempt)
            held = grasp(bus, ctx, target, depth)
            if held:
                break
            print('Grasp missed; opening the gripper and looking again.', flush=True)
            move_tip(bus, ctx, np.r_[target, BALL_Z + LIFT_HEIGHT], ctx.open_raw, 'open after miss', seed='lift')
            hint = estimate
        if not held:
            print('Could not find or pick up the ball. Parking at the zero pose.', flush=True)
            go_to(bus, args.port, args.usb_serial, ctx.calibration, ctx.poses['zero'], 'zero',
                  countdown=VISION_COUNTDOWN, rate=search_rate(args))
            return 2

        print('\n=== throw ===', flush=True)
        # Carry the ball to the prepare start at search speed instead of the slow default.
        play_segment(bus, args.port, args.usb_serial, segments['prepare'], *segment_speed(args, 'prepare'),
                     countdown=VISION_COUNTDOWN, approach_rate=search_rate(args))
        if not ball_held(bus, ctx):
            print('Ball dropped while carrying it; parking at the zero pose.', flush=True)
            go_to(bus, args.port, args.usb_serial, ctx.calibration, ctx.poses['zero'], 'zero',
                  countdown=VISION_COUNTDOWN, rate=search_rate(args))
            return 2
        play_segment(bus, args.port, args.usb_serial, segments['swing'], swing_speed, segment_speed(args, 'swing')[1],
                     countdown=VISION_COUNTDOWN, approach_rate=search_rate(args))
        go_to(bus, args.port, args.usb_serial, ctx.calibration, ctx.poses['zero'], 'zero',
              countdown=VISION_COUNTDOWN, rate=search_rate(args))
        print('Throw complete. Torque is ON, holding the zero pose.', flush=True)
        return 0
    finally:
        if own_camera:
            camera.close()


# ---------------------------------------------------------------- CLI

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('run', 'pose', 'convert', 'release', 'camera-check',
                                            'vision-calibrate', 'grasp-calibrate', 'vision', 'cup-calibrate',
                                            'find-cup', 'cup-throw'))
    parser.add_argument('pose', nargs='?', choices=('zero', *POSE_TIMES), help='pose: which sim pose')
    parser.add_argument('--port', help='connected serial port')
    parser.add_argument('--usb-serial', help='controller USB serial number')
    parser.add_argument('--episode', type=Path, default=DEFAULT_EPISODE)
    parser.add_argument('--calibration', type=Path, help='convert: motor calibration JSON')
    parser.add_argument('--mapping', type=Path, help='JSON with per-joint "sign" and "offset_deg" corrections')
    parser.add_argument('--arm-source', choices=('q', 'action'), default='q',
                        help='q = joint angles the sim achieved (default), action = raw sim commands')
    parser.add_argument('--grip-closed-raw', type=int, help='skip measuring: gripper raw command when holding the ball')
    parser.add_argument('--pickup-speed', type=float, default=0.5, help='speed factor for the pickup')
    parser.add_argument('--prepare-speed', type=float, default=PREPARE_SPEED,
                        help='speed factor for carrying the ball to the Kobe ready pose')
    parser.add_argument('--swing-speed', type=float, default=SWING_SPEED,
                        help='speed factor for the throw (0.6: fingertips leave at ~1.1 m/s, sim 1.8 m/s)')
    parser.add_argument('--throw-max-arm-speed', type=float, default=THROW_MAX_ARM_SPEED,
                        help='deg/s joint cap for prepare and swing (other moves use --max-arm-speed)')
    parser.add_argument('--max-arm-speed', type=float, default=tr.DEFAULT_MAX_ARM_SPEED, help='deg/s joint cap')
    parser.add_argument('--from', dest='start', choices=STEPS, default='zero',
                        help='run: resume at this step, e.g. prepare when the ball is already held')
    parser.add_argument('--camera', type=int, help='camera-check / vision-calibrate: OpenCV camera index')
    parser.add_argument('--color', choices=sorted(COLOR_PRESETS), default='orange', help='ping-pong ball colour')
    parser.add_argument('--cup-color', choices=sorted(COLOR_PRESETS), default='red', help='cup colour')
    parser.add_argument('--cup-search', choices=sorted(CUP_SEARCH_SECTORS), default='throwable',
                        help='find-cup / cup-throw: where to sweep (throwable = both sides, front = +-70 deg)')
    parser.add_argument('--aim-distance-offset-cm', type=float, default=0.0,
                        help='cup-throw: throw this much farther (+) or shorter (-) than the cup')
    parser.add_argument('--aim-angle-offset-deg', type=float, default=0.0,
                        help='cup-throw: aim this many degrees further right (+) or left (-) of the cup')
    parser.add_argument('--pick-depth-mm', type=float,
                        help='vision: override the fingertip height relative to the ball centre when closing '
                             f'(negative = lower; default: taught by grasp-calibrate, else {PICK_DEPTH_MM:g}); '
                             f'each retry goes {PICK_RETRY_STEP_MM:g} mm lower')
    parser.add_argument('--search-speed', type=float, default=SEARCH_SPEED,
                        help='vision / vision-calibrate: speed of searching and centring moves, as a fraction of '
                             '--max-arm-speed at the peak (pickup and throw keep their own speeds)')
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    args = parser.parse_args()
    if args.command == 'convert' and args.calibration is None:
        parser.error('convert requires --calibration PATH')
    if not 0 < args.search_speed <= 1:
        parser.error('--search-speed must be in (0, 1]')
    if args.command == 'pose' and args.pose is None:
        parser.error('pose needs one of: zero, ' + ', '.join(POSE_TIMES))
    if args.command == 'run' and args.start != 'zero' and args.grip_closed_raw is None:
        parser.error('--from needs --grip-closed-raw (measuring the grip would turn torque off mid-task)')
    if args.command in ('camera-check', 'vision-calibrate') and args.camera is None:
        parser.error(f'{args.command} needs --camera N (try 0, 1, 2 with camera-check)')

    try:
        if args.command == 'camera-check':
            camera_check(args)
            return 0
        if args.command == 'convert':
            calibration = json.loads(args.calibration.read_text(encoding='utf-8'))
            for problem in check_calibration(calibration):
                print(f'WARNING: {problem}', file=sys.stderr)
            mapping = load_mapping(args.mapping)
            times, raw, meta = convert(args.episode, calibration, mapping, args.grip_closed_raw, args.arm_source)
            recordings = segment_recordings(times, raw, calibration, args.usb_serial, args.port, meta, args.episode)
            folder = OUT / f'offline_{stamp()}'
            for name, recording in recordings.items():
                save_json(folder / f'{name}.json', recording)
                speed, cap = segment_speed(args, name)
                print(f'\n--- {name} ---')
                tr.make_plan(recording, speed, cap, enforce_speed=False)
            print(f'\nGripper: closed {meta["gripper_closed_raw"]}, open {meta["gripper_open_raw"]}. '
                  'No hardware was accessed.')
            return 0

        bus = tr.connect(args.port, args.usb_serial)
        try:
            if args.command == 'release':
                print_positions(capture(bus, args.port, args.usb_serial))
                tr.release_torque(bus)
                return 0
            if args.command == 'pose':
                snapshot = capture(bus, args.port, args.usb_serial)
                calibration = snapshot['calibration']
                problems = check_calibration(calibration)
                if problems:
                    raise RuntimeError('Calibration cannot be mapped to the simulator:\n  ' + '\n  '.join(problems))
                mapping = load_mapping(args.mapping)
                times, raw, _ = convert(args.episode, calibration, mapping, args.grip_closed_raw, args.arm_source)
                go_to(bus, args.port, args.usb_serial, calibration, named_poses(times, raw, mapping)[args.pose],
                      args.pose)
                return 0
            if args.command == 'vision-calibrate':
                vision_calibrate(bus, args, input)
                return 0
            if args.command == 'cup-calibrate':
                cup_calibrate(bus, args, input)
                return 0
            if args.command == 'find-cup':
                ctx = vision_session(bus, args)
                camera = cup_camera(ctx, args)
                try:
                    cup = find_cup(bus, ctx, camera, CUP_SEARCH_SECTORS[args.cup_search])
                    if cup is not None:
                        try:
                            aim = aim_throw(ctx, cup, args)
                            print(f'Throw aim: rotate by {aim["delta_deg"]:+.1f} deg, swing speed {aim["speed"]:.2f}, '
                                  f'predicted landing {describe_direction(aim["landing"])}.', flush=True)
                        except RuntimeError as error:
                            print(f'Not throwable: {error}', flush=True)
                    return 0 if cup is not None else 2
                finally:
                    camera.close()
            if args.command == 'grasp-calibrate':
                grasp_calibrate(bus, args, input)
                return 0
            if args.command in ('vision', 'cup-throw'):
                args.aim_cup = args.command == 'cup-throw'
                return autonomous_pick_and_throw(bus, args)
            calibration, recordings, poses = prepare_run(bus, args, input)
            return run_sequence(bus, args, calibration, recordings, poses, input)
        finally:
            if bus.is_connected:
                bus.disconnect(disable_torque=False)
    except KeyboardInterrupt:
        print('\nStopped by operator. If torque is on, the arm is holding its pose.', file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError, KeyError, ImportError) as error:
        print(f'Stopped: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
