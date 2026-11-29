"""Build replay sessions from the phone app's recordings.

Used by 07_replay_check.py (to test the live predictor) and by
live_detection/replay_phone.py (to stream a recorded session to the live
app as if it came from the phone).

A session joins one participant's recordings into one continuous stream:
seated_upright first (its first 10 s calibrate the predictor), the other
holds in random order, sit_to_stand last. Wherever it goes from sitting to
standing or back, one real transition cut from their own sit_to_stand
recording is put in between.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

import features
import transitions
from data_sources import parse_filename
from live_predictor import BRACE_FIELDS

ROOT = Path(__file__).resolve().parents[1]
APP_PARTICIPANTS = ["P07", "P08", "P09", "P10", "P11", "P12", "P13"]


def app_recordings(participant):
    """Brace files that were converted for training: named like the
    training recordings and with a headphone file. Others were never
    converted ('P10_s1_seated_slouch 2.csv' for its name; P11 seated_lean_right
    and P12 standing_tech_neck have no headphone file)."""
    folder = next(ROOT.glob(f"data/{participant}_[Dd]ata"))
    return sorted(
        p for p in folder.glob(f"{participant}_*.csv")
        if not p.stem.endswith(("_headphone", "_metadata"))
        and re.fullmatch(r"P\d+_s\d+_[a-z_]+", p.stem)
        and p.with_name(p.stem + "_headphone.csv").exists()
    )


def load_events(brace_file, offset_ms=0.0, overlap_only=False, order="time", receive_times=False):
    """Both streams of one app recording as a single list of
    (time_ms, kind, sample), or (time_ms, kind, sample, receive_s) with
    receive_times: when the phone received it, in seconds.

    order="time": sorted by sample time. order="arrival": in the order the
    phone received them, as live; brace samples come in Bluetooth bursts.
    overlap_only keeps just the span where both streams have data, so
    recordings can be joined without a gap: the headphone stream usually
    runs a few hundred ms past the brace one."""
    brace = pd.read_csv(brace_file)
    head = pd.read_csv(brace_file.with_name(brace_file.stem + "_headphone.csv"))
    if overlap_only:
        start = max(brace["timestamp_ms"].min(), head["timestamp_ms"].min())
        end = min(brace["timestamp_ms"].max(), head["timestamp_ms"].max())
        brace = brace[brace["timestamp_ms"].between(start, end)]
        head = head[head["timestamp_ms"].between(start, end)]
    head_fields = list(features.HEADPHONE_FIELDS)
    events = [(r, t + offset_ms, "brace", row) for r, t, row in
              zip(brace["phone_receive_time_s"], brace["timestamp_ms"],
                  brace[BRACE_FIELDS].to_dict("records"))]
    events += [(r, t + offset_ms, "head", row) for r, t, row in
               zip(head["phone_receive_time_s"], head["timestamp_ms"],
                   head[head_fields].to_dict("records"))]
    if order == "arrival":
        # Stable sort keeps each stream's own order for equal receive times
        events.sort(key=lambda e: e[0])
    else:
        events.sort(key=lambda e: (e[1], e[2] == "brace"))
    if receive_times:
        return [e[1:] + (e[0],) for e in events]
    return [e[1:] for e in events]


def feed(predictor, event):
    time_ms, kind, sample = event
    if kind == "brace":
        predictor.add_brace(time_ms, sample)
    else:
        predictor.add_headphone(time_ms, sample)


def activity_truth(posture):
    if posture.startswith(("seated", "neck")):
        return "seated"
    if posture.startswith("standing"):
        return "standing"
    return "moving"


def head_height_steps(headphone_file):
    """Times (app ms) and directions (+1 up, -1 down) of the head rising and
    dropping in a sit_to_stand recording, found offline: vertical
    acceleration integrated twice with a zero-phase high-pass filter, so
    head height becomes a square wave. In every Bluetooth recording the
    steps alternate up and down, one per transition. Only used to cut
    transition clips for the test; the live detector is in transitions.py."""
    head = pd.read_csv(headphone_file)
    gravity = head[["gravity_x", "gravity_y", "gravity_z"]].to_numpy()
    user_acc = head[["user_acc_x", "user_acc_y", "user_acc_z"]].to_numpy()
    vertical = -(user_acc * gravity).sum(axis=1) / np.linalg.norm(gravity, axis=1) * transitions.G
    b, a = butter(2, 0.15 / (features.NOMINAL_HZ / 2), "high")
    dt = 1 / features.NOMINAL_HZ
    velocity = filtfilt(b, a, np.cumsum(vertical) * dt)
    height = filtfilt(b, a, np.cumsum(velocity) * dt)

    steps = []
    level = 0
    for t, h in zip(head["timestamp_ms"], height):
        now = 1 if h > 0.04 else -1 if h < -0.04 else 0
        if now and now != level:
            if level:
                steps.append((t, now))
            level = now
    return steps


def transition_clips(participant, receive_times=False):
    """Single transitions cut from the participant's sit_to_stand recording:
    {+1: [stand-up clips], -1: [sit-down clips]}, each a list of events.

    The repetitions follow each other every 2-3 s, so a clip runs from
    halfway after the previous step to halfway before the next one: the
    brief pause on either side, without any of the neighbouring
    repetitions."""
    brace_file = next(f for f in app_recordings(participant) if f.stem.endswith("_sit_to_stand"))
    events = load_events(brace_file, overlap_only=True, order="arrival", receive_times=receive_times)
    clips = {1: [], -1: []}
    steps = head_height_steps(brace_file.with_name(brace_file.stem + "_headphone.csv"))
    # The first and last steps sit at the filter's edges
    for (before, _), (step_ms, direction), (after, _) in zip(steps, steps[1:-1], steps[2:]):
        start, end = (before + step_ms) / 2, (step_ms + after) / 2
        clips[direction].append([e for e in events if start <= e[0] <= end])
    return clips


def session_plan(participant, rng, receive_times=False):
    """The order of one continuous session: seated_upright first
    (calibration), the other holds in random order, and the sit_to_stand
    recording last. Wherever the session goes from sitting to standing or
    back, a single real transition from the participant's own sit_to_stand
    recording is put in between. Returns (posture, events) pairs; events
    as from load_events."""
    files = app_recordings(participant)
    upright = [f for f in files if f.stem.endswith("_seated_upright")]
    repetitions = [f for f in files if f.stem.endswith("_sit_to_stand")]
    holds = [f for f in files if f not in upright + repetitions]
    clips = transition_clips(participant, receive_times)
    used = {1: 0, -1: 0}

    plan = []
    position = "seated"
    for brace_file in upright + list(rng.permutation(holds)) + repetitions:
        posture = parse_filename(brace_file)[2]
        wanted = activity_truth(posture)
        if wanted in ("seated", "standing") and wanted != position:
            direction = 1 if wanted == "standing" else -1
            clip = clips[direction][used[direction] % len(clips[direction])]
            used[direction] += 1
            plan.append(("stand_up" if direction > 0 else "sit_down", clip))
            position = wanted
        plan.append((posture, load_events(brace_file, overlap_only=True, order="arrival",
                                          receive_times=receive_times)))
    return plan
