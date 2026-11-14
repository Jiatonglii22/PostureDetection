
"""Clean every recording and stack them into one table.

Usage:
    python analysis/02_preprocessing_data.py                    # data/combined (brace + AirPods)
    python analysis/02_preprocessing_data.py --source brace_only   # older brace-only recordings

Output: data/processed/combined_sensor_data.csv
        data/processed/recording_quality_summary.csv
"""

import argparse

import numpy as np
import pandas as pd

from data_sources import ROOT, SENSOR_COLUMNS as SOURCE_SENSOR_COLUMNS
from data_sources import SOURCES, add_source_argument, parse_filename


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

parser = argparse.ArgumentParser(description="Preprocess recordings.")
add_source_argument(parser)
args = parser.parse_args()

RAW_DIR = SOURCES[args.source]
PROCESSED_DIR = ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

SENSOR_COLUMNS = SOURCE_SENSOR_COLUMNS[args.source]

# Columns kept from every recording
EXPECTED_COLUMNS = ["timestamp_ms"] + SENSOR_COLUMNS

# The upper sensor appears to have been remounted rotated 180 degrees about
# its x axis when P01 resumed session 2 on 3-Nov. A 180-degree x rotation negates
# the y and z axes of both the accelerometer and the gyroscope. The raw files
# stay untouched; the correction is applied here. Evidence and rationale are in
# docs/baseline_pipeline.md.
# Only applies to the brace-only recordings in data/raw_imu_brace_only: a new combined
# recording can reuse one of these names without the sensor being flipped.
UPPER_FLIPPED_RECORDINGS = set() if args.source != "brace_only" else {
    "P01_s2_lift_squat",
    "P01_s2_lift_stoop",
    "P01_s2_seated_forward_lean",
    "P01_s2_seated_lean_left",
    "P01_s2_seated_reclined",
    "P01_s2_seated_slouch",
    "P01_s2_seated_tech_neck",
    "P01_s2_seated_twist",
    "P01_s2_sit_to_stand",
    "P01_s2_standing_slouch",
    "P01_s2_standing_tech_neck",
    "P01_s2_standing_upright",
    "P01_s2_walking",
}

UPPER_FLIP_COLUMNS = ["ay_upper", "az_upper", "gy_upper", "gz_upper"]


# --------------------------------------------------
# 2. PROCESS ONE RECORDING
# --------------------------------------------------

def preprocess_recording(file_path):

    participant, session, posture = parse_filename(file_path)

    df = pd.read_csv(file_path)

    # Check required columns
    missing_columns = [
        col for col in EXPECTED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{file_path.name} is missing columns: {missing_columns}"
        )

    # Keep only the expected columns
    extra_columns = ["alignment_error_ms"] if "alignment_error_ms" in df.columns else []
    df = df[EXPECTED_COLUMNS + extra_columns].copy()

    original_rows = len(df)

    # Convert measurements to numeric
    for col in EXPECTED_COLUMNS + extra_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove rows without valid timestamps
    df = df.dropna(subset=["timestamp_ms"])

    # Sort samples chronologically
    df = df.sort_values("timestamp_ms").reset_index(drop=True)

    # Remove duplicate timestamps, keeping the first observation
    duplicate_count = df["timestamp_ms"].duplicated().sum()
    df = df.drop_duplicates(
        subset="timestamp_ms",
        keep="first"
    ).reset_index(drop=True)

    # Correct the upper sensor's mounting where it was flipped
    upper_flip_corrected = file_path.stem in UPPER_FLIPPED_RECORDINGS

    if upper_flip_corrected:
        df[UPPER_FLIP_COLUMNS] = -df[UPPER_FLIP_COLUMNS]

    # Calculate elapsed time within this recording
    if len(df) > 0:
        df["elapsed_s"] = (
            df["timestamp_ms"] - df["timestamp_ms"].iloc[0]
        ) / 1000
    else:
        df["elapsed_s"] = np.nan

    # Add recording metadata
    recording_id = f"{participant}_{session}_{posture}"

    df.insert(0, "recording_id", recording_id)
    df.insert(1, "participant", participant)
    df.insert(2, "session", session)
    df.insert(3, "posture", posture)

    # Add sample index within the recording
    df.insert(4, "sample_index", np.arange(len(df)))

    # --------------------------------------------------
    # Recording quality metrics
    # --------------------------------------------------

    timestamp_diff = df["timestamp_ms"].diff().dropna()

    if len(timestamp_diff) > 0:
        median_interval_ms = timestamp_diff.median()
        sampling_rate_hz = (
            1000 / median_interval_ms
            if median_interval_ms > 0 else np.nan
        )

        duration_s = (
            df["timestamp_ms"].iloc[-1]
            - df["timestamp_ms"].iloc[0]
        ) / 1000

        large_gap_count = (
            timestamp_diff > 1.5 * median_interval_ms
        ).sum()
    else:
        median_interval_ms = np.nan
        sampling_rate_hz = np.nan
        duration_s = 0
        large_gap_count = 0

    sensor_missing_pct = (
        df[SENSOR_COLUMNS].isna().sum().sum()
        / (len(df) * len(SENSOR_COLUMNS)) * 100
        if len(df) > 0 else np.nan
    )

    quality = {
        "recording_id": recording_id,
        "participant": participant,
        "session": session,
        "posture": posture,
        "filename": file_path.name,
        "original_rows": original_rows,
        "processed_rows": len(df),
        "removed_duplicate_timestamps": int(duplicate_count),
        "upper_flip_corrected": upper_flip_corrected,
        "median_interval_ms": median_interval_ms,
        "estimated_sampling_rate_hz": sampling_rate_hz,
        "duration_s": duration_s,
        "large_timestamp_gaps": int(large_gap_count),
        "sensor_missing_pct": sensor_missing_pct,
    }

    if extra_columns:
        quality["median_pairing_gap_ms"] = df["alignment_error_ms"].median()

    return df.drop(columns=extra_columns), quality


# --------------------------------------------------
# 3. PROCESS ALL RECORDINGS
# --------------------------------------------------

all_recordings = []
quality_reports = []

csv_files = sorted(RAW_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        f"No CSV files found in {RAW_DIR}"
    )

print(f"Found {len(csv_files)} recordings in {RAW_DIR} ({args.source}).\n")

for file_path in csv_files:

    try:
        recording, quality = preprocess_recording(file_path)

        all_recordings.append(recording)
        quality_reports.append(quality)

        print(
            f"Processed: {file_path.name} "
            f"({len(recording)} samples)"
        )

    except Exception as e:
        print(f"ERROR processing {file_path.name}: {e}")


# --------------------------------------------------
# 4. COMBINE AND SAVE RESULTS
# --------------------------------------------------

if not all_recordings:
    raise RuntimeError("No recordings were successfully processed.")

combined_df = pd.concat(
    all_recordings,
    ignore_index=True
)

quality_df = pd.DataFrame(quality_reports)

# Save combined dataset
combined_path = PROCESSED_DIR / "combined_sensor_data.csv"
combined_df.to_csv(combined_path, index=False)

# Save quality report
quality_path = PROCESSED_DIR / "recording_quality_summary.csv"
quality_df.to_csv(quality_path, index=False)


# --------------------------------------------------
# 5. PRINT SUMMARY
# --------------------------------------------------

print("\n-----------------------------------")
print("PREPROCESSING COMPLETE")
print("-----------------------------------")

print(f"Successful recordings: {len(quality_df)}")
print(f"Upper-sensor flips corrected: {quality_df['upper_flip_corrected'].sum()}")
print(f"Total samples: {len(combined_df):,}")

print(
    f"Participants: "
    f"{combined_df['participant'].nunique()}"
)

print(
    f"Sessions: "
    f"{combined_df[['participant', 'session']].drop_duplicates().shape[0]}"
)

print(
    f"Postures: "
    f"{combined_df['posture'].nunique()}"
)

print("\nEstimated sampling frequency by recording:")
print(
    quality_df[
        ["recording_id", "estimated_sampling_rate_hz"]
    ].to_string(index=False)
)

print(f"\nCombined data saved to:\n{combined_path}")
print(f"Quality report saved to:\n{quality_path}")
