"""One Group 9 pick-and-toss cycle from the cup observation pose."""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import sim_deploy as sd
from cup_result import assess_cup_result, cup_contains_ball
from cup_vision import detect_red_white_cups
from so101_home_and_toss import max_error, read_individually
from station_profile import load_profile, load_recordings


STATION_MOVE_RATE = 6.0  # deg/s in the recorded station approach and vision moves


class StationStop(RuntimeError):
    """A camera or encoder observation no longer matches the recorded station."""


class CupViewMismatch(StationStop):
    """The visible target differs from the fixed station reference."""


def match_rim(frame, reference):
    """Match a complete rim in the recorded camera pose, including apparent size and tilt."""
    if frame.shape[:2] != (480, 640):
        raise StationStop("The station requires the calibrated 640 x 480 wrist view.")
    for hit in detect_red_white_cups(frame):
        if hit.kind != "rim":
            continue
        center, axes, angle = hit.rim_ellipse
        delta_angle = abs((angle - reference["angle_deg"] + 90) % 180 - 90)
        if (np.linalg.norm(np.subtract(center, reference["center_px"])) <= 14
                and np.max(np.abs(np.subtract(axes, reference["axes_px"]))) <= 14
                and delta_angle <= 7):
            return hit.rim_ellipse
    return None


def observe_cup(frames, reference, empty=True):
    matches = []
    for frame in frames:
        rim = match_rim(frame, reference)
        if rim is not None:
            if empty and cup_contains_ball(frame, rim):
                raise StationStop("An orange ball is already visible inside the target cup.")
            matches.append((frame, rim))
    if len(matches) < 2:
        raise CupViewMismatch("The target cup rim does not match its recorded position in two frames.")
    return matches


def reference_ellipse(reference):
    return (reference["center_px"], reference["axes_px"], reference["angle_deg"])


def measure_moved_cup(io, frames, profile, capture):
    from station_optics import estimate_station_shift, select_station_rim

    old, measured, new_views = {}, {}, {}
    for name in ("cup", "carry"):
        reference = reference_ellipse(profile["cup_views"][name])
        if name == "carry":
            io.move_pose("carry", 3039)
            frames = capture("carry_start")
        position = io.position()
        if max_error(position, profile["poses"][name], sd.ARM) > 2.5:
            raise StationStop(f"The {name} observation pose is outside its encoder tolerance.")
        ellipses = [select_station_rim(frame, reference) for frame in frames]
        if any(cup_contains_ball(frame, rim) for frame, rim in zip(frames, ellipses)):
            raise StationStop("An orange ball is already visible inside the target cup.")
        centers = np.asarray([rim[0] for rim in ellipses])
        axes = np.asarray([rim[1] for rim in ellipses])
        if np.max(np.ptp(centers, axis=0)) > 5 or np.max(np.ptp(axes, axis=0)) > 6:
            raise StationStop("The target cup is moving or the rim measurements are unstable.")
        rim = (np.median(centers, axis=0).tolist(), np.median(axes, axis=0).tolist(),
               float(np.median([rim[2] for rim in ellipses])))
        old[name] = {"joints": profile["cup_view_joints"][name], "ellipse": reference}
        measured[name] = {"joints": position, "ellipse": rim}
        new_views[name] = {"center_px": rim[0], "axes_px": rim[1], "angle_deg": rim[2]}
    optical = estimate_station_shift(old, measured)
    adjustment = io.adjust_cup(optical)
    return new_views, {"observations": measured, "optics": optical, "trajectory": adjustment}


def at_jaws(frame):
    """The held ball covers two fixed patches beside the finger in this wrist mount."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, (1, 70, 55), (29, 255, 255)) > 0
    return all(patch.mean() > 0.65 for patch in (orange[5:52, 55:285], orange[80:120, 95:230]))


def verify_grip(io, frames, closed):
    gap = (io.position()[sd.GRIPPER] - closed) * sd.DEG_PER_TICK
    if not 1.5 <= gap <= 4.5 or sum(at_jaws(frame) for frame in frames) < 2:
        raise StationStop("The gripper encoder and wrist images do not confirm a held ball.")


def lock_ball(io, profile, capture):
    tip = np.asarray(profile["pickup_seed_xy_m"], dtype=float)
    locks = {}
    for level in ("search", "hover"):
        reference = profile["references"][level]
        for i in range(4):
            offsets = [(0., 0.)]
            if level == "search" and i == 0:
                offsets += [(0.010, 0.), (-0.010, 0.), (0., 0.010), (0., -0.010)]
            for index, offset in enumerate(offsets):
                view_xy = tip + offset
                try:
                    q = io.view(level, view_xy)
                except sd.Unreachable:
                    continue
                tag = f"{level}_{i}" if index == 0 else f"{level}_{i}_near_{index}"
                frames = capture(tag, 6)
                hits = [sd.detect_ball(frame, "orange", reference["radius_px"]) for frame in frames]
                hits = np.asarray([hit for hit in hits if hit is not None])
                if len(hits) >= 5:
                    if np.max(np.ptp(hits[:, :2], axis=0)) > 7:
                        raise StationStop(f"The ball is moving in the {level} view.")
                    tip = view_xy
                    break
            else:
                raise StationStop(f"No stable orange ball in the {level} view at the pickup mark.")
            estimate = sd.ball_from_view(reference, q, tip, np.median(hits, axis=0))
            correction = np.linalg.norm(estimate - tip)
            if np.linalg.norm(estimate - profile["pickup_xy_m"]) > 0.020:
                raise StationStop("The ball is outside the measured 2 cm pickup neighborhood.")
            if correction > (0.020 if level == "search" and i == 0 else 0.012):
                raise StationStop(f"The {level} correction exceeds this station's local calibration.")
            tip = estimate
            if correction < 0.0018:
                locks[level] = tip
                break
        else:
            raise StationStop(f"The {level} view did not converge on the ball.")
    if np.linalg.norm(locks["search"] - locks["hover"]) > 0.004:
        raise StationStop("The two pickup heights disagree by more than 4 mm.")
    return locks["hover"]


def reserve_output(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "result.json").exists():
        raise FileExistsError(f"Run output already exists at {output}")
    with (output / "cycle.started").open("x", encoding="utf-8") as marker:
        marker.write(sd.stamp() + "\n")


def run_station(io, profile, output, *, reserved=False):
    """Run one cycle. IO supplies motor operations and frames for live runs or evidence replay."""
    output = Path(output)
    if not reserved:
        reserve_output(output)
    began = time.monotonic()
    result = {"sweep_requested": False, "release_commanded": False, "release_confirmed": False,
              "hit": False, "stages": []}

    def stage(name):
        result["stages"].append({"name": name, "elapsed_s": round(time.monotonic() - began, 3)})
        print(name, flush=True)

    def capture(tag, count=3):
        frames = io.frames(tag, count)
        if len(frames) != count:
            raise StationStop(f"Expected {count} frames at {tag}.")
        for i, frame in enumerate(frames):
            if frame is None or frame.shape[:2] != (480, 640):
                raise StationStop(f"Unexpected wrist image at {tag}.")
            if tag == "landing" or i == len(frames) - 1:
                if not cv2.imwrite(str(output / f"{tag}_{i+1}.jpg"), frame):
                    raise OSError(f"Could not save the {tag} image.")
        return frames

    try:
        closed = profile["grip_closed_raw"]
        stage("Check the starting pose and empty target cup")
        io.check_start()
        frames = capture("station_start")
        cup_refs = profile["cup_views"]
        try:
            observe_cup(frames, cup_refs["cup"])
        except CupViewMismatch:
            stage("Measure the shifted cup from two poses and validate a corrected trajectory")
            cup_refs, result["cup_adjustment"] = measure_moved_cup(io, frames, profile, capture)
        stage("Locate the pickup ball at two heights")
        io.move_pose("ball_high", io.open_raw)
        xy = lock_ball(io, profile, capture)
        result["pickup_xy_m"] = xy.tolist()
        stage("Descend, close, lift and verify the ball")
        if not io.grasp(xy):
            raise StationStop("The gripper did not register a ball after lifting.")
        verify_grip(io, capture("held_lift"), closed)
        stage("Carry and verify the cup from two poses")
        for name in ("carry", "cup"):
            io.move_pose(name, closed)
            frames = capture(name)
            verify_grip(io, frames, closed)
            cup_views = observe_cup(frames, cup_refs[name])
        before, _ = cup_views[-1]
        stage("Move to the release start and verify the grip")
        io.segment("prepare")
        verify_grip(io, capture("held_ready"), closed)
        stage("Execute one short toss")
        result["sweep_requested"] = True
        io.segment("sweep")
        result["release_commanded"] = True
        if io.position()[sd.GRIPPER] < 2950:
            raise StationStop("The gripper did not reach its release opening.")
        result["release_confirmed"] = True
        stage("Return to the observation pose and inspect the cup")
        io.segment("return")
        after = observe_cup(capture("landing"), cup_refs["cup"], empty=False)
        hits = sum(assess_cup_result(before, frame, rim) for frame, rim in after)
        result.update(hit=bool(hits >= 2), landing_frames_with_ball=int(hits),
                      outcome="ball_in_cup" if hits >= 2 else "landing_unconfirmed")
        return result
    except (Exception, KeyboardInterrupt) as exc:
        result.update(outcome="stopped", reason=str(exc) or "Interrupted")
        if result["sweep_requested"] and not result["release_confirmed"]:
            # A replay can stop after the gripper has opened; record its actual state for recovery.
            try:
                grip = io.position()[sd.GRIPPER]
                result.update(gripper_after_stop_raw=grip, release_confirmed=grip >= 2950)
            except Exception as read_error:
                result["gripper_read_error"] = str(read_error)
        raise
    finally:
        result["elapsed_s"] = round(time.monotonic() - began, 3)
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


class Hardware:
    def __init__(self, bus, camera, profile, args, output):
        self.bus, self.camera, self.profile, self.output = bus, camera, profile, output
        # sim_deploy specifies vision speed as a fraction of the peak; its smoothstep peaks at 1.5x.
        args.search_speed = 1.5 * STATION_MOVE_RATE / args.max_arm_speed
        self.ctx = sd.vision_context(bus, args, profile["grip_closed_raw"])
        if self.ctx.calibration != profile["calibration"] or self.ctx.mapping != profile["mapping"]:
            raise StationStop("The motor calibration or mapping differs from the Group 9 station.")
        self.ctx.vision = profile
        self.open_raw = self.ctx.open_raw
        self.recordings = load_recordings(profile, args.port, args.usb_serial)
        self.make_plans()

    def make_plans(self):
        self.plans = {name: sd.tr.make_plan(rec, 1., 32. if name == "sweep" else 10., verbose=False)
                      for name, rec in self.recordings.items()}

    def adjust_cup(self, optical):
        from station_adjust import adjust_cup_recordings

        self.recordings, report = adjust_cup_recordings(self.recordings, optical["delta_xy_m"],
                                                        uncertainty_m=optical["uncertainty_m"])
        self.make_plans()
        return report

    def position(self):
        return read_individually(self.bus, "Present_Position")

    def check_start(self):
        sd.tr.check_health(self.bus)
        if set(read_individually(self.bus, "Torque_Enable").values()) != {1}:
            raise StationStop("Start from the powered cup observation pose.")
        pose = self.position()
        if max_error(pose, self.profile["poses"]["cup"], sd.ARM) > 2.5 or abs(pose[sd.GRIPPER] - 3039) > 35:
            raise StationStop("Start from the recorded cup observation pose with the gripper fully open.")
        if tuple(self.camera.size) != (640, 480):
            raise StationStop("The camera resolution differs from the station calibration.")

    def frames(self, tag, count=3):
        if tag == "station_start":
            # The USB camera starts overexposed before its gain settles on the white cup lining.
            start = time.monotonic()
            previous = None
            stable = 0
            while time.monotonic() - start < 4.0:
                image = self.camera.frame()
                brightness = float(np.mean(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)))
                stable = stable + 1 if previous is not None and abs(brightness - previous) < 2 else 0
                previous = brightness
                if stable >= 2 and time.monotonic() - start > 0.7:
                    break
            else:
                raise StationStop("Wrist camera exposure did not settle at the observation pose.")
        return [self.camera.frame() for _ in range(count)]

    def move_pose(self, name, gripper_raw):
        ctx = self.ctx
        pose = self.profile["poses"][name] | {sd.GRIPPER: gripper_raw}
        sd.go_to(self.bus, ctx.args.port, ctx.args.usb_serial, ctx.calibration, pose, name,
                 countdown=sd.VISION_COUNTDOWN)

    def view(self, level, tip_xy):
        if not sd.reachable(self.ctx, tip_xy):
            raise sd.Unreachable("Pickup is outside the calibrated workspace.")
        height = self.profile["references"][level]["height_m"]
        return sd.move_tip(self.bus, self.ctx, np.r_[tip_xy, sd.BALL_Z + height],
                           self.open_raw, f"cup_station_{level}")

    def grasp(self, xy):
        if not sd.reachable(self.ctx, xy):
            raise StationStop("The measured grasp cannot be reached.")
        return sd.grasp(self.bus, self.ctx, xy, depth=0.0)  # The station closes at the ball center.

    def segment(self, name):
        ctx = self.ctx
        sd.tr.replay(self.bus, ctx.args.port, ctx.args.usb_serial, self.recordings[name], self.plans[name],
                     self.output / f"{name}.csv", return_to_start=False, countdown=sd.VISION_COUNTDOWN,
                     max_start_offset=4. if name == "return" else 2.5, label=name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "run", "replay"))
    parser.add_argument("--evidence", type=Path, help="Original trial directory for offline replay")
    parser.add_argument("--output", type=Path, help="New directory for this run's images and result")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--port")
    parser.add_argument("--usb-serial")
    parser.add_argument("--record-video", action="store_true", help="Record the live cycle from the wrist camera")
    args = parser.parse_args(argv)
    profile = load_profile()
    output = args.output or sd.HERE / "logs" / ("cup_station_" + sd.stamp())
    output.mkdir(parents=True, exist_ok=True)
    if args.command == "replay":
        if args.evidence is None:
            parser.error("replay requires --evidence")
        from cup_station_replay import replay
        result = replay(profile, args.evidence, output)
        print(json.dumps(result, indent=2))
        return 0 if result["hit"] else 2
    if not args.port or not args.usb_serial:
        parser.error("check and run require --port and --usb-serial")
    if args.command == "run":
        reserve_output(output)
    opts = SimpleNamespace(port=args.port, usb_serial=args.usb_serial, episode=sd.DEFAULT_EPISODE,
                           mapping=None, arm_source="q", pickup_speed=0.21, max_arm_speed=90.)
    bus = sd.tr.connect(args.port, args.usb_serial)
    camera = None
    old_rate = sd.tr.SLOW_RATE
    try:
        if args.command == "run" and args.record_video:
            from station_video import RecordingCamera

            camera = RecordingCamera(args.camera, output / "cycle.mp4")
        else:
            camera = sd.Camera(args.camera, 640, 480, "orange")
        io = Hardware(bus, camera, profile, opts, output)
        if args.command == "check":
            io.check_start()
            frames = io.frames("station_start")
            cv2.imwrite(str(output / "station_check.jpg"), frames[-1])
            reference = profile["cup_views"]["cup"]
            moved = False
            try:
                matches = observe_cup(frames, reference, empty=False)
            except CupViewMismatch:
                from station_optics import select_station_rim

                matches = []
                for frame in frames:
                    try:
                        matches.append((frame, select_station_rim(frame, reference_ellipse(reference))))
                    except ValueError:
                        continue
                moved = True
            visible = len(matches) >= 2
            occupied = sum(cup_contains_ball(frame, rim) for frame, rim in matches) >= 2 if visible else None
            report = {"ready": visible and not occupied and not moved, "cup_occupied": occupied,
                      "requires_two_view_measurement": visible and moved, "target_identified": visible,
                      "joints": io.position(), "motion": False}
            if not visible:
                report["reason"] = "The target cup could not be identified within the station's calibrated image region."
            (output / "check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(report, indent=2))
            return 0 if report["ready"] else 2
        sd.tr.SLOW_RATE = STATION_MOVE_RATE
        result = run_station(io, profile, output, reserved=True)
        print(json.dumps(result, indent=2))
        return 0 if result["hit"] else 2
    finally:
        sd.tr.SLOW_RATE = old_rate
        try:
            if camera is not None:
                camera.close()
        finally:
            bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (StationStop, RuntimeError, OSError, ValueError) as exc:
        print(f"Station stopped: {exc}", file=sys.stderr)
        sys.exit(2)
