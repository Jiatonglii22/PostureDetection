"""Visual check that the brace and AirPods recordings are synchronized.

Plots the full raw recordings of all three sensors on one shared clock, shades
the part that made it into the combined file, and estimates any remaining time
offset between the brace and the AirPods.

How to read it: a movement felt by both the torso and the head (e.g. a quick
forward bow at the start of each recording) should produce spikes at the same
moment in every panel. If the AirPods spike is shifted left or right, the
recordings are offset by that amount.

Usage:
    python analysis/sync_check.py                          # every combined recording
    python analysis/sync_check.py P01_s1_seated_upright    # one recording

Output: results/sync_check/<recording>.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sync_sensors import align_imu_to_host_clock  # noqa: E402

IMU_DIR = ROOT / "data" / "raw_imu"
AIRPODS_DIR = ROOT / "data" / "raw_airpods"
COMBINED_DIR = ROOT / "data" / "combined"
OUTPUT_DIR = ROOT / "results" / "sync_check"

# Shortest overlap that gives a meaningful offset estimate
MIN_OVERLAP_FOR_LAG_S = 5
MAX_LAG_S = 0.5
GRID_HZ = 50

# Chart colors (validated categorical slots 1-3, fixed order) and chrome
SERIES = {
    "upper": "#2a78d6",
    "lower": "#eb6834",
    "airpods": "#1baf7a",
}
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
OVERLAP_FILL = "#eeede8"


def magnitude(df, columns):
    return np.sqrt((df[columns] ** 2).sum(axis=1)).to_numpy()


def load_recording(name):
    imu = pd.read_csv(IMU_DIR / f"{name}.csv")
    airpods = pd.read_csv(AIRPODS_DIR / f"{name}.csv")
    combined = pd.read_csv(COMBINED_DIR / f"{name}.csv")

    imu = imu.sort_values("timestamp_ms").drop_duplicates("timestamp_ms")
    airpods = airpods.sort_values("sensor_timestamp_ns").drop_duplicates("sensor_timestamp_ns")

    imu_ns = align_imu_to_host_clock(imu["timestamp_ms"], imu["host_timestamp_ns"])
    airpods_ns = airpods["sensor_timestamp_ns"].to_numpy(dtype=np.int64)
    t0 = min(imu_ns.min(), airpods_ns.min())

    # rotation speed in deg/s for all three sensors (AirPods report rad/s)
    signals = {
        "upper": ((imu_ns - t0) / 1e9, magnitude(imu, ["gx_upper", "gy_upper", "gz_upper"])),
        "lower": ((imu_ns - t0) / 1e9, magnitude(imu, ["gx_lower", "gy_lower", "gz_lower"])),
        "airpods": (
            (airpods_ns - t0) / 1e9,
            np.degrees(magnitude(
                airpods, ["rotationRateX", "rotationRateY", "rotationRateZ"]
            )),
        ),
    }

    combined_s = (combined["aligned_timestamp_ns"].to_numpy(dtype=np.int64) - t0) / 1e9
    overlap = (combined_s.min(), combined_s.max()) if len(combined_s) else None

    stats = {
        "combined_rows": len(combined),
        "median_pair_gap_ms": combined["alignment_error_ms"].median(),
    }
    return signals, overlap, stats


def estimate_lag(signals, overlap):
    """Lag (s) of the AirPods relative to the upper brace sensor, by cross-correlation.

    Positive: AirPods events appear later than the same events on the brace.
    Returns (lag_s, correlation), or None if the overlap is too short.
    """
    if overlap is None or overlap[1] - overlap[0] < MIN_OVERLAP_FOR_LAG_S:
        return None

    grid = np.arange(overlap[0], overlap[1], 1 / GRID_HZ)
    brace = np.interp(grid, *signals["upper"])
    head = np.interp(grid, *signals["airpods"])

    brace = (brace - brace.mean()) / (brace.std() or 1)
    head = (head - head.mean()) / (head.std() or 1)

    max_shift = int(MAX_LAG_S * GRID_HZ)
    best = (0, -np.inf)
    for shift in range(-max_shift, max_shift + 1):
        if shift >= 0:
            a, b = brace[: len(brace) - shift], head[shift:]
        else:
            a, b = brace[-shift:], head[: len(head) + shift]
        corr = float(np.mean(a * b))
        if corr > best[1]:
            best = (shift, corr)

    return best[0] / GRID_HZ, best[1]


def plot(name, signals, overlap, stats, lag):
    labels = {
        "upper": "Brace, upper sensor",
        "lower": "Brace, lower sensor",
        "airpods": "AirPods (head)",
    }

    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True, facecolor=SURFACE)

    for ax, key in zip(axes, ["upper", "lower", "airpods"]):
        ax.set_facecolor(SURFACE)
        if overlap:
            ax.axvspan(*overlap, color=OVERLAP_FILL, zorder=0, lw=0)
        t, y = signals[key]
        ax.plot(t, y, color=SERIES[key], lw=1.5, zorder=2)

        ax.set_title(labels[key], loc="left", fontsize=10, color=INK, pad=4)
        ax.set_ylabel("deg/s", color=MUTED, fontsize=9)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.tick_params(colors=MUTED, labelsize=9, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")

    if overlap:
        axes[0].text(
            overlap[0], 1.0, "  In combined file", transform=axes[0].get_xaxis_transform(),
            va="top", ha="left", fontsize=8.5, color=INK_SECONDARY,
        )

    axes[-1].set_xlabel("Time since first sample (s), computer clock", color=INK_SECONDARY)

    overlap_s = overlap[1] - overlap[0] if overlap else 0
    if lag is None:
        lag_text = (
            f"Offset estimate needs at least {MIN_OVERLAP_FOR_LAG_S} s of overlap"
        )
    else:
        lag_text = (
            f"Estimated AirPods offset: {lag[0] * 1000:+.0f} ms "
            f"(correlation {lag[1]:.2f}; reliable only if a movement shows in every panel)"
        )

    fig.suptitle(
        f"Sync check: {name}", x=0.01, ha="left", fontsize=13, color=INK, y=0.995
    )
    fig.text(
        0.01, 0.945,
        f"Rotation speed of each sensor. Overlap {overlap_s:.1f} s, "
        f"{stats['combined_rows']} combined rows, median pairing gap "
        f"{stats['median_pair_gap_ms']:.1f} ms. {lag_text}.",
        ha="left", fontsize=9, color=INK_SECONDARY, wrap=True,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="Recording names (default: all combined files)")
    args = parser.parse_args()

    names = [n.removesuffix(".csv") for n in args.names] or sorted(
        p.stem for p in COMBINED_DIR.glob("*.csv")
    )
    if not names:
        sys.exit(f"No combined recordings found in {COMBINED_DIR}")

    for name in names:
        try:
            signals, overlap, stats = load_recording(name)
        except FileNotFoundError as error:
            print(f"Skipping {name}: {error}")
            continue

        lag = estimate_lag(signals, overlap)
        path = plot(name, signals, overlap, stats, lag)

        overlap_s = overlap[1] - overlap[0] if overlap else 0
        lag_text = "too short to estimate" if lag is None else f"{lag[0] * 1000:+.0f} ms"
        print(f"{name}: overlap {overlap_s:.1f} s, AirPods offset {lag_text} -> {path}")


if __name__ == "__main__":
    main()
