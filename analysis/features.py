"""Window rules and feature computation shared by training and live use.

04_extract_features.py (offline) and live_predictor.py (streaming) both call
summarize_window, so a model trained on the offline windows sees exactly the
same features live. 07_replay_check.py verifies this.
"""

import numpy as np

WINDOW_SECONDS = 2
WINDOW_MS = WINDOW_SECONDS * 1000
NOMINAL_HZ = 50

# A window is kept only if it really covers its 2 seconds: at least half the
# samples a gap-free 50 Hz recording would have (Bluetooth recordings average
# about 63), and no gap longer than MAX_GAP_MS between consecutive samples or
# between a window edge and the nearest sample.
MIN_SAMPLES = WINDOW_SECONDS * NOMINAL_HZ // 2
MAX_GAP_MS = 250

# Calibration: average of the first seconds of sitting upright.
BASELINE_SECONDS = 10

# Each brace sample is paired with the nearest AirPods sample no more than
# this far away; brace samples with none are dropped (as in
# standardize_data_files.py).
PAIRING_TOLERANCE_MS = 15

# Phone app headphone fields -> combined column names. Gravity arrives in g
# and is converted to m/s^2, the unit of the Sensor Logger recordings.
HEADPHONE_FIELDS = {
    "pitch_rad": "airpods_pitch",
    "roll_rad": "airpods_roll",
    "rotation_x": "airpods_rotationRateX",
    "rotation_y": "airpods_rotationRateY",
    "rotation_z": "airpods_rotationRateZ",
    "user_acc_x": "airpods_accelerationX",
    "user_acc_y": "airpods_accelerationY",
    "user_acc_z": "airpods_accelerationZ",
    "gravity_x": "airpods_gravityX",
    "gravity_y": "airpods_gravityY",
    "gravity_z": "airpods_gravityZ",
}
GRAVITY_TO_MS2 = 9.80665
GRAVITY_COLUMNS = {"airpods_gravityX", "airpods_gravityY", "airpods_gravityZ"}


def summarize_window(times_ms, values, start_ms, end_ms):
    """Mean and standard deviation of the samples in [start_ms, end_ms).

    times_ms and values must already be limited to that interval. Returns
    (means, stds), or None if the window doesn't meet the coverage rules.
    """
    if len(times_ms) < MIN_SAMPLES:
        return None
    edges = np.concatenate(([start_ms], times_ms, [end_ms]))
    if np.diff(edges).max() > MAX_GAP_MS:
        return None
    if np.isnan(values).any():
        return None
    return values.mean(axis=0), values.std(axis=0)
