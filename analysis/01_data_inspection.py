"""Check every recording's columns, sampling rate, duration and timestamp quality.

Usage:
    python analysis/01_data_inspection.py                    # data/combined (brace + AirPods)
    python analysis/01_data_inspection.py --source brace_only  # older brace-only recordings

Output: data/processed/raw_inspection_summary.csv
"""

import argparse

import numpy as np
import pandas as pd

from data_sources import ROOT, SENSOR_COLUMNS, SOURCES, add_source_argument, parse_filename

parser = argparse.ArgumentParser(description="Inspect raw recordings.")
add_source_argument(parser)
args = parser.parse_args()

RAW_DIR = SOURCES[args.source]
OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SENSOR_COLS = SENSOR_COLUMNS[args.source]
EXPECTED_COLUMNS = ["timestamp_ms"] + SENSOR_COLS
if args.source == "combined":
    EXPECTED_COLUMNS += ["alignment_error_ms"]

results = []

for file in sorted(RAW_DIR.glob("*.csv")):

    df = pd.read_csv(file)

    try:
        participant, session, posture = parse_filename(file)
    except ValueError as error:
        print(error)
        continue

    # Validate columns
    missing_columns = [
        col for col in EXPECTED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        print(f"Missing columns in {file.name}: {missing_columns}")
        continue

    # Timestamp analysis
    timestamps = df["timestamp_ms"].dropna()
    dt = timestamps.diff().dropna()

    median_dt = dt.median()
    mean_dt = dt.mean()

    sampling_hz = (
        1000 / median_dt if median_dt > 0 else np.nan
    )

    # Recording duration
    duration = (
        (timestamps.max() - timestamps.min()) / 1000
        if len(timestamps) > 1 else np.nan
    )

    effective_sampling_hz = (
        (len(timestamps) - 1) / duration
        if duration > 0 else np.nan
    )

    # Timestamp quality
    duplicate_timestamps = timestamps.duplicated().sum()
    nonpositive_intervals = (dt <= 0).sum()
    # In combined files, a gap also appears where a brace sample had no AirPods
    # sample close enough to pair with, because the sync drops that row.
    large_gaps = (dt > 1.5 * median_dt).sum()

    # Missing sensor values
    missing_pct = (
        df[SENSOR_COLS].isna().sum().sum()
        / (len(df) * len(SENSOR_COLS)) * 100
        if len(df) > 0 else np.nan
    )

    row = {
        "filename": file.name,
        "participant": participant,
        "session": session,
        "posture": posture,
        "n_samples": len(df),
        "duration_s": duration,
        "median_interval_ms": median_dt,
        "mean_interval_ms": mean_dt,
        "sampling_hz": sampling_hz,
        "effective_sampling_hz": effective_sampling_hz, 
        "missing_sensor_pct": missing_pct,
        "duplicate_timestamps": duplicate_timestamps,
        "nonpositive_intervals": nonpositive_intervals,
        "large_gaps": large_gaps,
    }

    if args.source == "combined":
        # how far apart each brace sample and its paired AirPods sample are
        row["median_pairing_gap_ms"] = df["alignment_error_ms"].median()
        row["max_pairing_gap_ms"] = df["alignment_error_ms"].max()

    results.append(row)

# Export summary
summary = pd.DataFrame(results)

summary.to_csv(
    OUTPUT_DIR / "raw_inspection_summary.csv",
    index=False
)

print(f"\nDATASET SUMMARY ({args.source}: {RAW_DIR})")
print("======================")

if not summary.empty:
    print(f"Total recordings: {len(summary)}")
    print(f"Participants: {summary['participant'].nunique()}")
    print(f"Unique postures: {summary['posture'].nunique()}")

    print("\nSampling frequency:")
    print(summary["sampling_hz"].describe())

    print("\nRecording duration:")
    print(summary["duration_s"].describe())

    short = summary[summary["duration_s"] < 30]
    if not short.empty:
        print("\nRecordings shorter than 30 s:")
        print(short[["filename", "duration_s"]].to_string(index=False))

    print("\nSaved raw_inspection_summary.csv")
else:
    print("No valid CSV recordings found.")
