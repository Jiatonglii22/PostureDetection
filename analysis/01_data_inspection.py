
from pathlib import Path
import pandas as pd
import numpy as np

# Project paths
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_COLUMNS = [
    "timestamp_ms",
    "ax_upper", "ay_upper", "az_upper",
    "gx_upper", "gy_upper", "gz_upper",
    "ax_lower", "ay_lower", "az_lower",
    "gx_lower", "gy_lower", "gz_lower"
]

results = []

for file in sorted(RAW_DIR.rglob("*.csv")):

    df = pd.read_csv(file)

    # Extract metadata from filename
    # Example: P01_s1_seated_forward_lean.csv
    parts = file.stem.split("_")

    participant = parts[0] if len(parts) > 0 else None
    session = parts[1] if len(parts) > 1 else None
    posture = "_".join(parts[2:]) if len(parts) > 2 else None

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

    # Timestamp quality
    duplicate_timestamps = timestamps.duplicated().sum()
    nonpositive_intervals = (dt <= 0).sum()
    large_gaps = (dt > 1.5 * median_dt).sum()

    # Missing sensor values
    sensor_cols = EXPECTED_COLUMNS[1:]
    missing_pct = (
        df[sensor_cols].isna().sum().sum()
        / (len(df) * len(sensor_cols)) * 100
        if len(df) > 0 else np.nan
    )

    results.append({
        "filename": file.name,
        "participant": participant,
        "session": session,
        "posture": posture,
        "n_samples": len(df),
        "duration_s": duration,
        "median_interval_ms": median_dt,
        "mean_interval_ms": mean_dt,
        "sampling_hz": sampling_hz,
        "missing_sensor_pct": missing_pct,
        "duplicate_timestamps": duplicate_timestamps,
        "nonpositive_intervals": nonpositive_intervals,
        "large_gaps": large_gaps
    })

# Export summary
summary = pd.DataFrame(results)

summary.to_csv(
    OUTPUT_DIR / "recording_quality_summary.csv",
    index=False
)

print("\nDATASET SUMMARY")
print("======================")

if not summary.empty:
    print(f"Total recordings: {len(summary)}")
    print(f"Participants: {summary['participant'].nunique()}")
    print(f"Unique postures: {summary['posture'].nunique()}")

    print("\nSampling frequency:")
    print(summary["sampling_hz"].describe())

    print("\nRecording duration:")
    print(summary["duration_s"].describe())

    print("\nSaved recording_quality_summary.csv")
else:
    print("No valid CSV recordings found.")
