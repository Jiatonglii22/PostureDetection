"""Turn the preprocessed recordings into fixed-length feature windows.

Input:  data/processed/combined_sensor_data.csv (from 02_preprocessing_data.py)
Output: data/processed/window_features.csv
        data/processed/session_baselines.csv

Uses every sensor column 02_preprocessing_data.py kept: the brace IMUs, plus
the AirPods head motion when the data came from data/combined.

Rationale: docs/baseline_pipeline.md
"""

from pathlib import Path

import pandas as pd

from data_sources import AIRPODS_COLUMNS, BRACE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"

SAMPLING_HZ = 50
WINDOW_SECONDS = 2
WINDOW_SAMPLES = SAMPLING_HZ * WINDOW_SECONDS
BASELINE_SECONDS = 10
BASELINE_SAMPLES = SAMPLING_HZ * BASELINE_SECONDS
BASELINE_POSTURE = "seated_upright"

EXPECTED_INTERVAL_MS = 1000 / SAMPLING_HZ

METADATA_COLUMNS = ["recording_id", "participant", "session", "posture"]

combined = pd.read_csv(PROCESSED_DIR / "combined_sensor_data.csv")

# Brace columns always; AirPods columns when the data includes them
SENSOR_COLUMNS = BRACE_COLUMNS + [c for c in AIRPODS_COLUMNS if c in combined.columns]
MEAN_COLUMNS = [f"mean_{col}" for col in SENSOR_COLUMNS]
STD_COLUMNS = [f"std_{col}" for col in SENSOR_COLUMNS]


def extract_windows(recording):
    """Return one row of mean and std features per complete window.

    Windows never cross a gap in the timestamps, so every window really is
    2 seconds of consecutive samples. In combined recordings a gap appears
    where a brace sample had no AirPods sample to pair with.
    """
    values = recording[SENSOR_COLUMNS].to_numpy()
    metadata = recording[METADATA_COLUMNS].iloc[0].to_dict()
    sample_index = recording["sample_index"].to_numpy()

    # Split the recording into runs of consecutive 20 ms samples
    gap = recording["timestamp_ms"].diff().fillna(EXPECTED_INTERVAL_MS) != EXPECTED_INTERVAL_MS
    run_ids = gap.cumsum().to_numpy()

    rows = []
    for run in pd.unique(run_ids):
        # rows are sorted, so each run is one consecutive block
        run_positions = (run_ids == run).nonzero()[0]
        run_start, run_end = run_positions[0], run_positions[-1] + 1

        # Non-overlapping, so no two windows share samples.
        # A partial window at the end of a run is dropped.
        for start in range(run_start, run_end - WINDOW_SAMPLES + 1, WINDOW_SAMPLES):
            window = values[start:start + WINDOW_SAMPLES]
            row = dict(metadata, window_start_sample=int(sample_index[start]))
            row.update(zip(MEAN_COLUMNS, window.mean(axis=0)))
            row.update(zip(STD_COLUMNS, window.std(axis=0)))
            rows.append(row)

    return rows


# Report timing gaps rather than silently windowing across them
intervals = combined.groupby("recording_id")["timestamp_ms"].diff().dropna()
gap_count = int((intervals != EXPECTED_INTERVAL_MS).sum())
if gap_count:
    print(f"Timestamp gaps found: {gap_count} (windows are not allowed to cross them)")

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

if windows.empty:
    raise RuntimeError(
        f"No complete {WINDOW_SECONDS}-second windows. Recordings may be too short."
    )

windows.to_csv(PROCESSED_DIR / "window_features.csv", index=False)
baselines.to_csv(PROCESSED_DIR / "session_baselines.csv", index=False)

print(f"Windows: {len(windows):,} from {windows['recording_id'].nunique()} recordings")
print(f"Sensor columns: {len(SENSOR_COLUMNS)} "
      f"({'brace + AirPods' if len(SENSOR_COLUMNS) > len(BRACE_COLUMNS) else 'brace only'})")
print(f"Window length: {WINDOW_SECONDS} s, features per window: "
      f"{len(MEAN_COLUMNS) + len(STD_COLUMNS)}")
print(f"Session baselines: {len(baselines)}")
print(f"Saved to {PROCESSED_DIR}")
