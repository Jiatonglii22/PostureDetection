"""Evaluate a baseline posture model on people it has not seen.

Input:  data/processed/window_features.csv
        data/processed/session_baselines.csv (from 04_extract_features.py)
Output: results/baseline_metrics.csv       (mean per task and calibration)
        results/baseline_fold_metrics.csv  (per held-out person and seed)
        results/confusion_*.png            (calibrated runs)

Rationale: docs/baseline_pipeline.md
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [0, 1, 2, 3, 4]
N_TREES = 200
OTHER_SESSION = {"s1": "s2", "s2": "s1"}
HEATMAP_COLORS = LinearSegmentedColormap.from_list(
    "share_of_row", ["#eef5fd", "#86b6ef", "#256abf", "#0d366b"]
)


def activity_label(posture):
    if posture.startswith("seated"):
        return "seated"
    if posture.startswith("standing"):
        return "standing"
    return "moving"


# Each task maps posture labels to the classes it predicts.
# Postures missing from a mapping are left out of that task.
SEATED_POSTURES = [
    "seated_upright", "seated_slouch", "seated_tech_neck",
    "seated_forward_lean", "seated_reclined", "seated_lean_left",
    "seated_lean_right", "seated_twist",
]
ALL_POSTURES = SEATED_POSTURES + [
    "standing_upright", "standing_slouch", "standing_tech_neck",
    "lift_squat", "lift_stoop", "sit_to_stand", "walking",
]

TASKS = {
    "upright_vs_slouch": {
        "seated_upright": "upright",
        "seated_slouch": "slouch",
    },
    "seated_4_postures": {
        "seated_upright": "upright",
        "seated_slouch": "slouch",
        "seated_tech_neck": "tech neck",
        "seated_forward_lean": "forward lean",
    },
    "seated_8_postures": {p: p.replace("seated_", "") for p in SEATED_POSTURES},
    "activity": {p: activity_label(p) for p in ALL_POSTURES},
    "all_15_labels": {p: p for p in ALL_POSTURES},
}

# Tasks that get a confusion matrix figure.
FIGURE_TASKS = ["upright_vs_slouch", "seated_4_postures"]

windows = pd.read_csv(PROCESSED_DIR / "window_features.csv")
baselines = pd.read_csv(PROCESSED_DIR / "session_baselines.csv")

MEAN_COLUMNS = [c for c in windows.columns if c.startswith("mean_")]
STD_COLUMNS = [c for c in windows.columns if c.startswith("std_")]
FEATURE_COLUMNS = MEAN_COLUMNS + STD_COLUMNS


def calibrated_features(data):
    """Subtract the upright baseline from the same person's *other* session.

    Using the other session means no window is calibrated with samples from
    its own recording, which would inflate the upright class. It is stricter
    than live use, where calibration and prediction share one wearing.
    """
    keys = data[["participant", "session"]].copy()
    keys["session"] = keys["session"].map(OTHER_SESSION)
    matched = keys.merge(baselines, on=["participant", "session"], how="left")

    if matched[MEAN_COLUMNS].isna().any().any():
        raise ValueError("A window has no baseline from its other session")

    features = data[FEATURE_COLUMNS].to_numpy(copy=True)
    features[:, : len(MEAN_COLUMNS)] -= matched[MEAN_COLUMNS].to_numpy()
    return features


def evaluate(features, data, class_map, seed):
    """Hold out each participant in turn; return fold metrics and predictions."""
    labels = data["posture"].map(class_map)
    in_task = labels.notna().to_numpy()
    folds = []
    pooled_true = []
    pooled_pred = []

    for person in sorted(data["participant"].unique()):
        held_out = (data["participant"] == person).to_numpy()
        train = in_task & ~held_out
        test = in_task & held_out

        # The core guarantee of this evaluation.
        overlap = set(data.loc[train, "participant"]) & set(data.loc[test, "participant"])
        assert not overlap, f"Participant in both train and test: {overlap}"

        model = RandomForestClassifier(
            n_estimators=N_TREES,
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
        )
        model.fit(features[train], labels[train])

        true = labels[test].to_numpy()
        pred = model.predict(features[test])
        majority_class = labels[train].value_counts().idxmax()

        folds.append({
            "held_out": person,
            "seed": seed,
            "n_test_windows": int(test.sum()),
            "accuracy": accuracy_score(true, pred),
            "macro_f1": f1_score(true, pred, average="macro"),
            "majority_baseline_accuracy": float(np.mean(true == majority_class)),
        })
        pooled_true.extend(true)
        pooled_pred.extend(pred)

    return folds, pooled_true, pooled_pred


def save_confusion_figure(true, pred, task, path):
    """Sequential one-hue heatmap, labelled with row percentages."""
    classes = sorted(set(true))
    counts = confusion_matrix(true, pred, labels=classes)
    shares = counts / counts.sum(axis=1, keepdims=True)

    size = max(5, 1.5 + 1.15 * len(classes))
    fig, ax = plt.subplots(figsize=(size, size), facecolor="#fcfcfb")
    ax.pcolormesh(shares, cmap=HEATMAP_COLORS, vmin=0, vmax=1,
                  edgecolors="#fcfcfb", linewidth=2)
    ax.set_aspect("equal")
    ax.invert_yaxis()

    for row in range(len(classes)):
        for col in range(len(classes)):
            ink = "white" if shares[row, col] > 0.55 else "#0b0b0b"
            ax.text(col + 0.5, row + 0.5, f"{shares[row, col]:.0%}", ha="center",
                    va="center", color=ink, fontsize=11)

    centers = np.arange(len(classes)) + 0.5
    ax.set_xticks(centers, classes, rotation=30, ha="right")
    ax.set_yticks(centers, classes)
    ax.set_xlabel("Predicted", color="#52514e")
    ax.set_ylabel("Actual", color="#52514e")
    ax.tick_params(length=0, colors="#0b0b0b")
    for spine in ax.spines.values():
        spine.set_visible(False)

    title = task.replace("_", " ").capitalize()
    ax.set_title(title + "\nHeld-out people, calibrated", color="#0b0b0b",
                 fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


CALIBRATIONS = {
    "none": windows[FEATURE_COLUMNS].to_numpy(),
    "other_session": calibrated_features(windows),
}

fold_rows = []

for task, class_map in TASKS.items():
    for calibration, features in CALIBRATIONS.items():
        all_true = []
        all_pred = []

        for seed in SEEDS:
            folds, true, pred = evaluate(features, windows, class_map, seed)
            for fold in folds:
                fold.update(task=task, calibration=calibration)
            fold_rows.extend(folds)
            all_true.extend(true)
            all_pred.extend(pred)

        if calibration == "other_session" and task in FIGURE_TASKS:
            save_confusion_figure(
                all_true, all_pred, task, RESULTS_DIR / f"confusion_{task}.png"
            )

fold_metrics = pd.DataFrame(fold_rows)

# Average seeds within each person first, so the min and max reflect
# differences between people rather than between random seeds.
per_person = (
    fold_metrics
    .groupby(["task", "calibration", "held_out"], as_index=False)
    [["accuracy", "macro_f1", "majority_baseline_accuracy"]]
    .mean()
)
summary = (
    per_person
    .groupby(["task", "calibration"], as_index=False)
    .agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_worst_person=("accuracy", "min"),
        accuracy_best_person=("accuracy", "max"),
        macro_f1_mean=("macro_f1", "mean"),
        majority_baseline_accuracy=("majority_baseline_accuracy", "mean"),
    )
)
summary["task"] = pd.Categorical(summary["task"], categories=list(TASKS))
summary = summary.sort_values(["task", "calibration"]).round(3)

fold_metrics.to_csv(RESULTS_DIR / "baseline_fold_metrics.csv", index=False)
summary.to_csv(RESULTS_DIR / "baseline_metrics.csv", index=False)

print(summary.to_string(index=False))
print(f"\nSaved to {RESULTS_DIR}")
