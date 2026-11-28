"""Turn the preprocessed recordings into fixed-length feature windows.

Input:  data/processed/combined_sensor_data.csv (from 02_preprocessing_data.py)
Output: data/processed/window_features.csv
        data/processed/session_baselines.csv

Uses every sensor column 02_preprocessing_data.py kept: the brace IMUs, plus
the AirPods head motion when the data came from data/combined.

Windows are cut by time, not by sample count. The USB recordings (P01-P06)
arrive every 20 ms, but the Bluetooth recordings (P07 onward) lose about 40%
of brace samples, so their intervals mix 20, 40, 60 ms and longer. A window
is the samples whose time falls in [start, start + 2 s). Mean and standard
deviation are computed from the samples actually received, with no
interpolation: interpolating would smooth the Bluetooth recordings and
lower their standard deviation compared with the USB ones.

Rationale: docs/baseline_pipeline.md
"""

from pathlib import Path

import pandas as pd

from data_sources import AIRPODS_COLUMNS, BRACE_COLUMNS
from features import BASELINE_SECONDS, MAX_GAP_MS, WINDOW_MS, WINDOW_SECONDS, summarize_window

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"

# Window rules (length, minimum samples, longest gap) live in features.py,
# shared with the live predictor.

# Calibration baseline: the first BASELINE_SECONDS of each session's
# seated_upright recording. Windows overlapping this period are flagged so
# 05 can leave them out of testing.
BASELINE_POSTURE = "seated_upright"

METADATA_COLUMNS = ["recording_id", "participant", "session", "posture"]

combined = pd.read_csv(PROCESSED_DIR / "combined_sensor_data.csv")

# Brace columns always; AirPods columns when the data includes them
SENSOR_COLUMNS = BRACE_COLUMNS + [c for c in AIRPODS_COLUMNS if c in combined.columns]
MEAN_COLUMNS = [f"mean_{col}" for col in SENSOR_COLUMNS]
STD_COLUMNS = [f"std_{col}" for col in SENSOR_COLUMNS]


def extract_windows(recording):
    """Return one row of mean and std features per complete window, plus a
    count of windows dropped for too few samples or a long gap."""
    metadata = recording[METADATA_COLUMNS].iloc[0].to_dict()
    is_baseline_recording = metadata["posture"] == BASELINE_POSTURE

    time_ms = recording["timestamp_ms"].to_numpy(dtype=float)
    time_ms = time_ms - time_ms[0]
    values = recording[SENSOR_COLUMNS].to_numpy(dtype=float)

    window_index = (time_ms // WINDOW_MS).astype(int)
    # The last window is usually cut short by the end of the recording
    last_full = int(time_ms[-1] // WINDOW_MS) - 1

    rows = []
    dropped = 0
    for index in range(last_full + 1):
        in_window = window_index == index
        summary = summarize_window(
            time_ms[in_window], values[in_window],
            index * WINDOW_MS, (index + 1) * WINDOW_MS,
        )
        if summary is None:
            dropped += 1
            continue
        means, stds = summary

        start_s = index * WINDOW_SECONDS
        row = dict(
            metadata,
            window_start_s=start_s,
            n_samples=int(in_window.sum()),
            overlaps_baseline=bool(is_baseline_recording and start_s < BASELINE_SECONDS),
        )
        row.update(zip(MEAN_COLUMNS, means))
        row.update(zip(STD_COLUMNS, stds))
        rows.append(row)

    return rows, dropped


window_rows = []
baseline_rows = []
dropped_total = 0

for recording_id, recording in combined.groupby("recording_id", sort=True):
    recording = recording.sort_values("timestamp_ms")
    rows, dropped = extract_windows(recording)
    window_rows.extend(rows)
    dropped_total += dropped

    if recording["posture"].iloc[0] == BASELINE_POSTURE:
        elapsed_s = (recording["timestamp_ms"] - recording["timestamp_ms"].iloc[0]) / 1000
        first_seconds = recording.loc[elapsed_s < BASELINE_SECONDS, SENSOR_COLUMNS]
        baseline = first_seconds.mean().add_prefix("mean_").to_dict()
        baseline["participant"] = recording["participant"].iloc[0]
        baseline["session"] = recording["session"].iloc[0]
        baseline["baseline_samples"] = len(first_seconds)
        baseline_rows.append(baseline)

windows = pd.DataFrame(window_rows)
baselines = pd.DataFrame(baseline_rows)

if windows.empty:
    raise RuntimeError(
        f"No complete {WINDOW_SECONDS}-second windows. Recordings may be too short."
    )

windows.to_csv(PROCESSED_DIR / "window_features.csv", index=False)
baselines.to_csv(PROCESSED_DIR / "session_baselines.csv", index=False)

print(f"Windows: {len(windows):,} from {windows['recording_id'].nunique()} recordings "
      f"({dropped_total} dropped for too few samples or a gap over {MAX_GAP_MS} ms)")
print(f"Sensor columns: {len(SENSOR_COLUMNS)} "
      f"({'brace + AirPods' if len(SENSOR_COLUMNS) > len(BRACE_COLUMNS) else 'brace only'})")
print(f"Window length: {WINDOW_SECONDS} s, features per window: "
      f"{len(MEAN_COLUMNS) + len(STD_COLUMNS)}")
print(f"Session baselines: {len(baselines)}")
print("\nWindows per participant (samples per window, median):")
print(
    windows.groupby("participant")
    .agg(windows=("recording_id", "size"), samples_per_window=("n_samples", "median"))
    .to_string()
)
print(f"Saved to {PROCESSED_DIR}")
