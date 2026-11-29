"""Train and save the two-stage model the live predictor uses.

Stage 1, activity: seated, standing or moving, uncalibrated. (Calibrating it
raised held-out standing recall only from 42% to 49% on the Bluetooth
participants. Sitting versus standing is mostly decided by the transition
tracking in live_predictor.py; stage 1 supplies "moving" and the fallback.)
Stage 2, seated posture: upright, slouch, forward lean or tech neck, on
features calibrated against the wearer's upright baseline. Only asked when
stage 1 says seated.

Both stages are random forests, the reference model in
docs/baseline_pipeline.md, trained on 2-second windows from
04_extract_features.py.
"""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier

import features

BUNDLE_VERSION = 1

# Stage 2 classes. Other seated postures (reclined, leans, twist, neck
# movements) aren't trained on: the live model will give them the nearest of
# these. Change this mapping to change what the app reports.
POSTURE_CLASSES = {
    "seated_upright": "upright",
    "seated_slouch": "slouch",
    "seated_forward_lean": "forward_lean",
    "seated_tech_neck": "tech_neck",
}


def activity_label(posture):
    # The neck movements are done sitting upright, so they count as seated
    if posture.startswith(("seated", "neck")):
        return "seated"
    if posture.startswith("standing"):
        return "standing"
    return "moving"


def feature_columns(windows):
    means = [c for c in windows.columns if c.startswith("mean_")]
    stds = [c for c in windows.columns if c.startswith("std_")]
    return means, stds


def calibrate(windows, baselines, mean_columns):
    """Copy of windows with each session's upright baseline subtracted from
    the mean features."""
    matched = windows[["participant", "session"]].merge(
        baselines, on=["participant", "session"], how="left"
    )
    if matched[mean_columns].isna().any().any():
        raise ValueError("A window has no upright baseline from its session")
    calibrated = windows.copy()
    calibrated[mean_columns] = windows[mean_columns].to_numpy() - matched[mean_columns].to_numpy()
    return calibrated


def random_forest(seed):
    return RandomForestClassifier(
        n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=seed
    )


def train_bundle(windows, baselines, seed=0):
    """Train both stages on the given windows; return everything the live
    predictor needs, as one dictionary."""
    # Windows inside the calibration period are part of the baseline itself
    windows = windows[~windows["overlaps_baseline"].astype(bool)].reset_index(drop=True)
    mean_columns, std_columns = feature_columns(windows)
    columns = mean_columns + std_columns

    activity_model = random_forest(seed)
    activity_model.fit(windows[columns].to_numpy(), windows["posture"].map(activity_label).to_numpy())

    calibrated = calibrate(windows, baselines, mean_columns)
    in_stage_2 = calibrated["posture"].isin(POSTURE_CLASSES)
    posture_model = random_forest(seed)
    posture_model.fit(
        calibrated.loc[in_stage_2, columns].to_numpy(),
        calibrated.loc[in_stage_2, "posture"].map(POSTURE_CLASSES).to_numpy(),
    )

    # Live, one window is predicted at a time: parallel workers only add delay
    activity_model.n_jobs = 1
    posture_model.n_jobs = 1

    return {
        "bundle_version": BUNDLE_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "trained_on": sorted(windows["participant"].unique()),
        "n_windows": {"activity": len(windows), "posture": int(in_stage_2.sum())},
        # Sensor channels in the order the feature vector uses them
        "sensor_columns": [c[len("mean_"):] for c in mean_columns],
        "feature_columns": columns,
        "posture_classes": dict(POSTURE_CLASSES),
        "activity_model": activity_model,
        "posture_model": posture_model,
        "window_rules": {
            "window_ms": features.WINDOW_MS,
            "min_samples": features.MIN_SAMPLES,
            "max_gap_ms": features.MAX_GAP_MS,
            "baseline_seconds": features.BASELINE_SECONDS,
            "pairing_tolerance_ms": features.PAIRING_TOLERANCE_MS,
        },
    }


def check_bundle(bundle):
    """Stop if the bundle was trained with different window rules or sensor
    channels than this code computes."""
    rules = {
        "window_ms": features.WINDOW_MS,
        "min_samples": features.MIN_SAMPLES,
        "max_gap_ms": features.MAX_GAP_MS,
        "baseline_seconds": features.BASELINE_SECONDS,
        "pairing_tolerance_ms": features.PAIRING_TOLERANCE_MS,
    }
    if bundle.get("bundle_version") != BUNDLE_VERSION:
        raise ValueError(f"Model bundle version {bundle.get('bundle_version')}, expected {BUNDLE_VERSION}")
    if bundle["window_rules"] != rules:
        raise ValueError(f"Model trained with window rules {bundle['window_rules']}, code uses {rules}")
    expected = [f"{p}_{c}" for p in ("mean", "std") for c in bundle["sensor_columns"]]
    if bundle["feature_columns"] != expected:
        raise ValueError("Model feature columns don't match its sensor columns")
    return bundle


def predict_proba(model, feature_rows):
    """Class probabilities as a DataFrame, one column per class."""
    return pd.DataFrame(model.predict_proba(np.atleast_2d(feature_rows)), columns=model.classes_)
