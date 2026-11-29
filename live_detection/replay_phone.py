"""Pretend to be the phone: stream a recorded session to the live receiver.

Usage (with the app or bridge.py running):
    python live_detection/replay_phone.py P07
    python live_detection/replay_phone.py P11 --speed 4 --url http://127.0.0.1:8765

Plays one Bluetooth participant's recordings (P07-P13) as one continuous
session, in the order and at the pace the phone received the samples:
seated_upright first, the other holds in random order, sit_to_stand last,
with a real stand-up or sit-down from their own sit_to_stand recording
wherever the session switches between sitting and standing. It's the same
kind of session analysis/07_replay_check.py tests the predictor on.

It asks the receiver to reset and calibrate at the start (the wearer sits
upright for the first 10 s), and prints each recording as it begins so you
can compare it with what the app shows.

Note: the saved model was trained on all 7 Bluetooth participants,
including the one replayed, so it will do better here than on a new person.
For a fair check use 07_replay_check.py.
"""

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from replay_sessions import APP_PARTICIPANTS, session_plan  # noqa: E402

BATCH_SECONDS = 0.1
GAP_MS = 20.0


def post(url, payload=None):
    data = json.dumps(payload if payload is not None else {}).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.loads(response.read())


def to_message(time_ms, kind, sample):
    return {"stream": "brace" if kind == "brace" else "headphone",
            "timestamp_ms": time_ms, **{k: float(v) for k, v in sample.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("participant", choices=APP_PARTICIPANTS)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    parser.add_argument("--seed", type=int, default=None,
                        help="order of the recordings (default: same order as 07_replay_check.py)")
    args = parser.parse_args()

    seed = int(args.participant[1:]) if args.seed is None else args.seed
    plan = session_plan(args.participant, np.random.default_rng(seed), receive_times=True)
    post(f"{args.url}/reset")
    post(f"{args.url}/calibrate")

    # Join the parts: each starts GAP_MS after the previous one ended, on
    # both the sample clock and the phone's receive clock
    clock_end = 0.0
    receive_end = 0.0
    wall_start = time.monotonic()
    for index, (posture, events) in enumerate(plan):
        first_time = min(e[0] for e in events)
        first_receive = min(e[3] for e in events)
        shift = clock_end - first_time + (GAP_MS if index else 0.0)
        receive_shift = receive_end - first_receive + (GAP_MS / 1000 if index else 0.0)
        print(f"{(receive_end) / 60:5.1f} min  {posture}")

        batch = []
        batch_due = None
        for time_ms, kind, sample, receive_s in events:
            due = (receive_s + receive_shift) / args.speed
            if batch_due is None:
                batch_due = due
            if due - batch_due >= BATCH_SECONDS / args.speed:
                # Send once the batch's last sample would have arrived
                wait = batch_due + BATCH_SECONDS / args.speed - (time.monotonic() - wall_start)
                if wait > 0:
                    time.sleep(wait)
                post(f"{args.url}/samples", batch)
                batch, batch_due = [], due
            batch.append(to_message(time_ms + shift, kind, sample))
        if batch:
            post(f"{args.url}/samples", batch)
        clock_end = max(e[0] for e in events) + shift
        receive_end = max(e[3] for e in events) + receive_shift

    print("Done.")


if __name__ == "__main__":
    main()
