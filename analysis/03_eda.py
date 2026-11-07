
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

raw_dir = Path("data/raw")

postures = [
    "seated_upright",
    "seated_slouch",
    "seated_tech_neck",
    "seated_forward_lean"
]

axes_names = ["x", "y", "z"]

# Create one figure per accelerometer axis
for axis in axes_names:

    fig, axes = plt.subplots(2, 1, figsize=(14, 9))

    for posture in postures:

        file = raw_dir / f"P01_s1_{posture}.csv"
        data = pd.read_csv(file)

        time = (
            data["timestamp_ms"] -
            data["timestamp_ms"].iloc[0]
        ) / 1000

        # Upper IMU
        axes[0].plot(
            time,
            data[f"a{axis}_upper"],
            label=posture,
            linewidth=1
        )

        # Lower IMU
        axes[1].plot(
            time,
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

    # Save figure
    # output_dir = Path("data/processed/EDA")
    # output_dir.mkdir(parents=True, exist_ok=True)

    # plt.savefig(
    #     output_dir / f"acceleration_{axis.upper()}_comparison.png",
    #     dpi=300,
    #     bbox_inches="tight"
    # )

    plt.show()
    plt.close()
