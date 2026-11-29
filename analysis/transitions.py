"""Detect standing up and sitting down from the AirPods, as they happen.

Standing still and sitting upright look almost the same to the back sensors
(the back is vertical in both), so the live predictor doesn't decide between
them window by window. Instead it tracks the transitions: the head rises
about 0.2-0.4 m when the wearer stands up, and drops as much when they sit
down. The AirPods measure this as vertical acceleration.

How a transition is found:
1. Vertical acceleration of the head: the AirPods' user acceleration
   (gravity removed) projected onto their gravity direction.
2. Integrated into vertical velocity with a leak (time constant TAU_S), so
   sensor bias doesn't build up.
3. A rise or drop is a lobe of that velocity beyond VELOCITY_ON_MS; the
   distance covered over the lobe must reach MIN_DISPLACEMENT_M.
4. The lower back must have moved too (gyro standard deviation over the
   last 2 s above GYRO_GATE_DPS). Rolling the head moves the AirPods up and
   down without moving the back, and gave nearly all the false detections
   without this check.
5. A transition back the other way within HOLD_OFF_S isn't accepted (the
   predictor applies this and checks 4).

Tuned on the 7 Bluetooth participants' sit_to_stand recordings, whose head
height alternates up and down with every repetition (0 of 166 transitions
detected in the wrong direction, 89% detected), and their other recordings
(1 false detection in about 95 minutes of holds and neck movements).
Details in docs/live_inference.md.
"""

import math

import numpy as np

G = 9.80665
TAU_S = 0.7
VELOCITY_ON_MS = 0.15
MIN_DISPLACEMENT_M = 0.06
GYRO_GATE_DPS = 8.0
GYRO_GATE_SECONDS = 2.0
# After a transition, the trunk straightening up again moves the head the
# opposite way (up after sitting down, down after standing up); a transition
# back within this time isn't accepted
HOLD_OFF_S = 3.0
LOWER_GYRO_FIELDS = ["gx_lower", "gy_lower", "gz_lower"]


def vertical_acceleration(gravity, user_acc):
    """Upward acceleration in m/s² from the AirPods' gravity and user
    acceleration vectors (both in g, as the app records them)."""
    norm = math.sqrt(sum(g * g for g in gravity))
    if norm == 0:
        return 0.0
    return -sum(g * a for g, a in zip(gravity, user_acc)) / norm * G


class HeightChangeDetector:
    """Feed AirPods samples in time order; add() returns +1 when the head
    has just risen (standing up), -1 when it has just dropped (sitting
    down), otherwise 0. The brace check is done by the caller."""

    def __init__(self):
        self.velocity = 0.0
        self.last_time_s = None
        self.lobe = 0
        self.displacement = 0.0

    def add(self, time_ms, gravity, user_acc):
        time_s = time_ms / 1000
        dt = 0.0 if self.last_time_s is None else min(max(time_s - self.last_time_s, 0.0), 0.1)
        self.last_time_s = time_s
        self.velocity = self.velocity * math.exp(-dt / TAU_S) + vertical_acceleration(gravity, user_acc) * dt

        direction = 0
        if self.lobe == 0:
            if abs(self.velocity) > VELOCITY_ON_MS:
                self.lobe = 1 if self.velocity > 0 else -1
                self.displacement = 0.0
        if self.lobe != 0:
            self.displacement += self.velocity * dt
            # The lobe ends when the velocity reverses or dies down
            if self.velocity * self.lobe < VELOCITY_ON_MS * 0.3:
                if abs(self.displacement) >= MIN_DISPLACEMENT_M:
                    direction = self.lobe
                self.lobe = 0
        return direction


def back_moved(times_ms, lower_gyro, end_ms):
    """True if the lower-back gyro varied enough in the GYRO_GATE_SECONDS
    up to end_ms: a real sit/stand bends the trunk forward and back.
    lower_gyro: rows of (gx, gy, gz) in deg/s."""
    times_ms = np.asarray(times_ms, dtype=float)
    inside = (times_ms > end_ms - GYRO_GATE_SECONDS * 1000) & (times_ms <= end_ms)
    if inside.sum() < 5:
        return False
    spread = np.asarray(lower_gyro, dtype=float)[inside].std(axis=0)
    return float(np.sqrt((spread ** 2).sum())) > GYRO_GATE_DPS
