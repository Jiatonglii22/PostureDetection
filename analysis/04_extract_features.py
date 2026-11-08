"""Turn the preprocessed recordings into fixed-length feature windows.

Input:  data/processed/combined_sensor_data.csv (from 02_preprocessing_data.py)
Output: data/processed/window_features.csv
        data/processed/session_baselines.csv

Rationale: docs/baseline_pipeline.md
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"

SAMPLING_HZ = 50
WINDOW_SECONDS = 2
WINDOW_SAMPLES = SAMPLING_HZ * WINDOW_SECONDS
BASELINE_SECONDS = 10
BASELINE_SAMPLES = SAMPLING_HZ * BASELINE_SECONDS
BASELINE_POSTURE = "seated_upright"

SENSOR_COLUMNS = [
    "ax_upper", "ay_upper", "az_upper",
    "gx_upper", "gy_upper", "gz_upper",
    "ax_lower", "ay_lower", "az_lower",
    "gx_lower", "gy_lower", "gz_lower",
]

METADATA_COLUMNS = ["recording_id", "participant", "session", "posture"]
MEAN_COLUMNS = [f"mean_{col}" for col in SENSOR_COLUMNS]
STD_COLUMNS = [f"std_{col}" for col in SENSOR_COLUMNS]


def extract_windows(recording):
    """Return one row of mean and std features per complete window."""
    values = recording[SENSOR_COLUMNS].to_numpy()
    metadata = recording[METADATA_COLUMNS].iloc[0].to_dict()
    rows = []

    # Non-overlapping, so no two windows share samples.
    # A partial window at the end of a recording is dropped.
    for start in range(0, len(values) - WINDOW_SAMPLES + 1, WINDOW_SAMPLES):
        window = values[start:start + WINDOW_SAMPLES]
        row = dict(metadata, window_start_sample=start)
        row.update(zip(MEAN_COLUMNS, window.mean(axis=0)))
        row.update(zip(STD_COLUMNS, window.std(axis=0)))
        rows.append(row)

    return rows


combined = pd.read_csv(PROCESSED_DIR / "combined_sensor_data.csv")

# Fails loudly if a recording has a sampling problem that would make a
# "2-second window" mean something else.
intervals = combined.groupby("recording_id")["timestamp_ms"].diff().dropna()
expected_interval_ms = 1000 / SAMPLING_HZ
if not np.isclose(intervals, expected_interval_ms).all():
    raise ValueError(
        f"Expected every sample interval to be {expected_interval_ms} ms"
    )

window_rows = []
baseline_rows = []

for recording_id, recording in combined.groupby("recording_id", sort=True):
    recording = recording.sort_values("sample_index")
    window_rows.extend(extract_windows(recording))

    if recording["posture"].iloc[0] == BASELINE_POSTURE:
        first_seconds = recording[SENSOR_COLUMNS].iloc[:BASELINE_SAMPLES]
        baseline = first_seconds.mean().add_prefix("mean_").to_dict()
        baseline["participant"] = recording["participant"].iloc[0]
        baseline["session"] = recording["session"].iloc[0]
        baseline_rows.append(baseline)

windows = pd.DataFrame(window_rows)
baselines = pd.DataFrame(baseline_rows)

windows.to_csv(PROCESSED_DIR / "window_features.csv", index=False)
baselines.to_csv(PROCESSED_DIR / "session_baselines.csv", index=False)

print(f"Windows: {len(windows):,} from {windows['recording_id'].nunique()} recordings")
print(f"Window length: {WINDOW_SECONDS} s, features per window: "
      f"{len(MEAN_COLUMNS) + len(STD_COLUMNS)}")
print(f"Session baselines: {len(baselines)}")
print(f"Saved to {PROCESSED_DIR}")
