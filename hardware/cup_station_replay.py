"""Replay the first physical trial's wrist images and encoder samples through the station controller."""

import json
import time
from pathlib import Path

import cv2
import numpy as np

import sim_deploy as sd
from so101_home_and_toss import in_range
from station_profile import load_recordings


class RecordedTrial:
    """Present archived observations to the same decisions used by a live run."""

    def __init__(self, profile, evidence):
        self.folder = Path(evidence)
        self.profile = profile
        self.end = self.read('shot_1_end.json')['registers']
        initial = self.read('initial.json')
        if initial['calibration'] != profile['calibration']:
            raise ValueError('Trial and station have different motor calibrations')
        self.recordings = load_recordings(profile, initial['port'], initial['usb_serial'])
        self.current = self.end['Present_Position'].copy()
        self.open_raw = int(self.read('verified_grasp_target.json')['joints']['gripper'])
        self.segment_seconds = {}
        self.still_repeats = []
        self.lock_views = {row['phase']: row for row in self.read('direct_lock_observations.json')}
        self.last_view = None
        with np.load(sd.DEFAULT_EPISODE, allow_pickle=False) as episode:
            self.seed = episode['q'][0, 0, :5].astype(float)

    def read(self, name):
        return json.loads((self.folder / name).read_text(encoding='utf-8'))

    def check_start(self):
        if set(self.end['Status'].values()) != {0} or set(self.end['Torque_Enable'].values()) != {1}:
            raise ValueError('Invalid motor state at the recorded observation pose')
        in_range(self.current, self.profile['calibration'])
        if self.current['gripper'] <= self.open_raw:
            raise ValueError('Expected the open gripper at the observation pose')
        return self.current.copy()

    def frames(self, tag, count=3):
        if tag == 'landing':
            if count != 3:
                raise ValueError('The trial has three distinct landing images')
            stems = ['shot_1_landing', 'shot_1_landing_1', 'shot_1_landing_2']
        else:
            names = {'station_start': 'recheck_cup_22', 'held_lift': 'after_lift',
                     'carry': 'recheck_carry_cup_0', 'cup': 'recheck_cup_22',
                     'held_ready': 'shot_1_before'}
            stem = 'lock_' + tag if tag.startswith(('search_', 'hover_')) else names[tag]
            if stem in self.lock_views:
                archived_xy = self.lock_views[stem]['tip']
                if self.last_view is None or np.linalg.norm(self.last_view - archived_xy) > .004:
                    raise ValueError(f'{stem}: requested camera pose differs from the saved view')
            self.still_repeats.append(tag)
            stems = [stem]
        images = []
        for stem in stems:
            image = cv2.imread(str(self.folder / (stem + '.jpg')))
            if image is None:
                raise ValueError(f'Missing recorded image for {tag}: {stem}')
            images.append(image)
        return images if len(images) == count else [images[0].copy() for _ in range(count)]

    def position(self):
        return self.current.copy()

    def move_pose(self, name, gripper_raw):
        self.current = self.profile['poses'][name].copy()
        self.current['gripper'] = gripper_raw
        in_range(self.current, self.profile['calibration'])
        if name == 'carry':
            self.current = self.read('recheck_carry_cup_0.json')['joints']
        elif name == 'cup':
            self.current = self.read('recheck_cup_22.json')['joints']

    def view(self, level, tip_xy):
        height = self.profile['references'][level]['height_m']
        self.last_view = np.asarray(tip_xy).copy()
        q = sd.ik_down(np.r_[tip_xy, sd.BALL_Z + height], sd.seed_towards(self.seed, tip_xy))
        self.current = sd.arm_to_raw(q, self.profile['mapping']) | {'gripper': self.open_raw}
        in_range(self.current, self.profile['calibration'])
        return q

    def grasp(self, xy):
        verified = self.read('verified_grasp_target.json')['verified_xy']
        if np.linalg.norm(np.asarray(xy) - verified) > .004:
            raise ValueError('Visual lock is outside the archived grasp tolerance')
        measured = self.read('pickup_result.json')
        self.current = measured['joints_after_lift']
        return (self.current['gripper'] - self.profile['grip_closed_raw']) * sd.DEG_PER_TICK >= sd.GRIP_HELD_DEG

    def segment(self, name):
        plan = sd.tr.make_plan(self.recordings[name], 1., 32., verbose=False)
        self.segment_seconds[name] = (len(plan['targets']) - 1) * sd.tr.PERIOD
        if name == 'prepare':
            self.current = self.read('cup_A_ready_measured.json')['registers']['Present_Position']
        elif name == 'sweep':
            self.current = self.read('shot_1_release.json')['actual']
        else:
            self.current = self.end['Present_Position'].copy()


def replay(profile, evidence, output):
    from cup_station import run_station

    started = time.monotonic()
    io = RecordedTrial(profile, evidence)
    report = run_station(io, profile, output)
    report.update(mode='recorded trial replay', replay_wall_seconds=round(time.monotonic()-started, 3),
                  planned_segment_seconds=io.segment_seconds, repeated_still_stages=io.still_repeats,
                  evidence_scope='Pre-release bursts reuse saved stills. Landing uses three distinct frames. '
                                 'Initial motor state comes from the end of the successful shot. The empty-cup '
                                 'baseline was acquired at the same survey pose while carrying the ball.')
    (Path(output) / 'replay.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report
