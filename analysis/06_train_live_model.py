"""Train the live model and save it.

Usage:
    python analysis/06_train_live_model.py                    # Bluetooth participants (default)
    python analysis/06_train_live_model.py --training all     # every participant

Input:  data/processed/window_features.csv
        data/processed/session_baselines.csv (from 04_extract_features.py)
Output: models/posture_live.joblib

The live system uses the phone app over Bluetooth. In 07_replay_check.py,
models trained on only the other Bluetooth participants beat models trained
on all other participants (USB ones included) on held-out Bluetooth people,
so the default leaves the USB recordings out. Details: docs/live_inference.md
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from live_model import train_bundle

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_PATH = ROOT / "models" / "posture_live.joblib"
BLUETOOTH_PARTICIPANTS = ["P07", "P08", "P09", "P10", "P11", "P12", "P13"]

parser = argparse.ArgumentParser(description="Train the live model.")
parser.add_argument(
    "--training", choices=["bluetooth", "all"], default="bluetooth",
    help="bluetooth: P07-P13, recorded like the live system (default). all: every participant.",
)
args = parser.parse_args()

windows = pd.read_csv(PROCESSED_DIR / "window_features.csv")
baselines = pd.read_csv(PROCESSED_DIR / "session_baselines.csv")
if args.training == "bluetooth":
    windows = windows[windows["participant"].isin(BLUETOOTH_PARTICIPANTS)]

bundle = train_bundle(windows, baselines)
bundle["training_set"] = args.training

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(bundle, MODEL_PATH, compress=3)

print(f"Trained on {len(bundle['trained_on'])} participants: {', '.join(bundle['trained_on'])}")
print(f"Windows: {bundle['n_windows']['activity']:,} for activity, "
      f"{bundle['n_windows']['posture']:,} for seated posture")
print(f"Activity classes: {list(bundle['activity_model'].classes_)}")
print(f"Posture classes:  {list(bundle['posture_model'].classes_)}")
print(f"Saved {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")
