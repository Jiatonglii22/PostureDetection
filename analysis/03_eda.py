"""Plot sensor signals for a few postures side by side.

Usage:
    python analysis/03_eda.py                                   # data/combined, P01 s1
    python analysis/03_eda.py --recording-prefix P02_s1
    python analysis/03_eda.py --source brace_only             # older brace-only recordings

One figure per accelerometer axis (upper and lower brace sensor), plus one
figure of AirPods head pitch and roll when the data includes the AirPods.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_sources import SOURCES, add_source_argument

parser = argparse.ArgumentParser(description="Plot signals for a few postures.")
add_source_argument(parser)
parser.add_argument("--recording-prefix", default="P01_s1", help="participant_session, e.g. P01_s1")
args = parser.parse_args()

raw_dir = SOURCES[args.source]

postures = [
    "seated_upright",
    "seated_slouch",
    "seated_forward_lean", 
    "seated_tech_neck", 
    "neck_up_down"
]

axes_names = ["x", "y", "z"]

# Load the recordings that exist for this participant and session
recordings = {}
for posture in postures:
    file = raw_dir / f"{args.recording_prefix}_{posture}.csv"
    if not file.exists():
        print(f"Skipping {posture}: {file} not found")
        continue
    data = pd.read_csv(file)
    data["time_s"] = (data["timestamp_ms"] - data["timestamp_ms"].iloc[0]) / 1000
    recordings[posture] = data

if not recordings:
    raise SystemExit(f"No recordings found for {args.recording_prefix} in {raw_dir}")

# Create one figure per accelerometer axis
for axis in axes_names:

    fig, axes = plt.subplots(2, 1, figsize=(14, 9))

    for posture, data in recordings.items():

        # Upper IMU
        axes[0].plot(
            data["time_s"],
            data[f"a{axis}_upper"],
            label=posture,
            linewidth=1
        )

        # Lower IMU
        axes[1].plot(
            data["time_s"],
            data[f"a{axis}_lower"],
            label=posture,
            linewidth=1
        )

    # Upper sensor formatting
    axes[0].set_title(
        f"Upper IMU: {axis.upper()} Acceleration by Posture"
    )
    axes[0].set_ylabel("Acceleration (g)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Lower sensor formatting
    axes[1].set_title(
        f"Lower IMU: {axis.upper()} Acceleration by Posture"
    )
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Acceleration (g)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.show()
    plt.close()

# AirPods head orientation (combined recordings only)
with_airpods = {p: d for p, d in recordings.items() if "airpods_pitch" in d.columns}

if with_airpods:
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

    for posture, data in with_airpods.items():
        axes[0].plot(data["time_s"], np.degrees(data["airpods_pitch"]), label=posture, linewidth=1)
        axes[1].plot(data["time_s"], np.degrees(data["airpods_roll"]), label=posture, linewidth=1)

    axes[0].set_title("AirPods: Head Pitch (forward/back tilt) by Posture")
    axes[0].set_ylabel("Pitch (degrees)")
    axes[1].set_title("AirPods: Head Roll (side tilt) by Posture")
    axes[1].set_ylabel("Roll (degrees)")
    axes[1].set_xlabel("Time (seconds)")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()
    plt.close()
