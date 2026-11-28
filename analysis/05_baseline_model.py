"""Compare posture models on people they have not seen.

Input:  data/processed/window_features.csv
        data/processed/session_baselines.csv (from 04_extract_features.py)
Output: results/baseline_metrics.csv       (mean per model, task and calibration)
        results/baseline_fold_metrics.csv  (per model, held-out person and seed)
        results/model_comparison.png       (accuracy of every model on every task)
        results/confusion_*.png            (reference model, calibrated)
        results/tech_neck_behavior.csv     (what the 3-posture model calls tech neck)

Every participant has one session, so calibration uses the first 10 seconds
of the same session's seated_upright recording. Those 10 seconds are never
tested on, under either calibration setting, so both settings score exactly
the same windows.

Rationale: docs/baseline_pipeline.md
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [0, 1, 2, 3, 4]
HEATMAP_COLORS = LinearSegmentedColormap.from_list(
    "share_of_row", ["#eef5fd", "#86b6ef", "#256abf", "#0d366b"]
)


def random_forest(seed):
    return RandomForestClassifier(
        n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=seed
    )


def gradient_boosting(seed):
    return HistGradientBoostingClassifier(class_weight="balanced", random_state=seed)


def neural_network(seed):
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64,), max_iter=2000, random_state=seed),
    )


def logistic_regression(seed):
    return make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000)
    )


def linear_discriminant(seed):
    return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())


def svm_rbf(seed):
    return make_pipeline(StandardScaler(), SVC(class_weight="balanced"))


def nearest_neighbors(seed):
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))


# All models use default settings, with no tuning. The scaler sits inside each
# pipeline, so it is fitted on the training people only.
MODELS = {
    "random_forest": (random_forest, SEEDS),
    "gradient_boosting": (gradient_boosting, SEEDS),
    "neural_network": (neural_network, SEEDS),
    "logistic_regression": (logistic_regression, [0]),
    "linear_discriminant": (linear_discriminant, [0]),
    "svm_rbf": (svm_rbf, [0]),
    "nearest_neighbors": (nearest_neighbors, [0]),
}

# Fixed in advance, so the confusion matrices don't depend on which model
# happened to score highest.
REFERENCE_MODEL = "random_forest"


def activity_label(posture):
    # The neck movements are done sitting upright, so they count as seated
    if posture.startswith(("seated", "neck")):
        return "seated"
    if posture.startswith("standing"):
        return "standing"
    return "moving"


# Each task maps posture labels to the classes it predicts. Postures missing
# from a mapping are left out of that task. Tech neck appears only in
# seated_4_with_tech_neck: the other tasks keep the definitions used before
# the AirPods were added, so their results stay comparable.
SEATED_POSTURES = [
    "seated_upright", "seated_slouch", "seated_forward_lean",
    "seated_reclined", "seated_lean_left", "seated_lean_right", "seated_twist",
]
NECK_MOVEMENTS = ["neck_side_to_side", "neck_up_down", "neck_roll"]
ALL_POSTURES = SEATED_POSTURES + [
    "standing_upright", "standing_slouch", "sit_to_stand",
] + NECK_MOVEMENTS
assert len(ALL_POSTURES) == 13

UPRIGHT_SLOUCH_LEAN = {
    "seated_upright": "upright",
    "seated_slouch": "slouch",
    "seated_forward_lean": "forward lean",
}

TASKS = {
    "upright_vs_slouch": {
        "seated_upright": "upright",
        "seated_slouch": "slouch",
    },
    "seated_3_postures": UPRIGHT_SLOUCH_LEAN,
    # New with the AirPods: tech neck is mainly a head posture
    "seated_4_with_tech_neck": {**UPRIGHT_SLOUCH_LEAN, "seated_tech_neck": "tech neck"},
    "seated_7_postures": {p: p.replace("seated_", "") for p in SEATED_POSTURES},
    "activity": {p: activity_label(p) for p in ALL_POSTURES},
    "all_13_labels": {p: p for p in ALL_POSTURES},
}

# Tasks that get a confusion matrix figure.
FIGURE_TASKS = ["upright_vs_slouch", "seated_3_postures", "seated_4_with_tech_neck"]

windows = pd.read_csv(PROCESSED_DIR / "window_features.csv")
baselines = pd.read_csv(PROCESSED_DIR / "session_baselines.csv")

# The calibration baseline comes from the first seconds of seated_upright.
# Testing on those windows would compare them with themselves, so they are
# removed before anything else.
baseline_windows = windows["overlaps_baseline"].astype(bool)
print(f"Windows: {len(windows):,}, of which {int(baseline_windows.sum())} overlap a "
      "calibration baseline and are left out")
windows = windows[~baseline_windows].reset_index(drop=True)

# Features are whatever 04_extract_features.py produced: brace only, or brace + AirPods
MEAN_COLUMNS = [c for c in windows.columns if c.startswith("mean_")]
STD_COLUMNS = [c for c in windows.columns if c.startswith("std_")]
FEATURE_COLUMNS = MEAN_COLUMNS + STD_COLUMNS
print(f"Features per window: {len(FEATURE_COLUMNS)} "
      f"({'brace + AirPods' if any('airpods' in c for c in FEATURE_COLUMNS) else 'brace only'})")

# The evaluation holds out one person at a time, and calibration uses the
# start of each session's seated_upright recording. Check both are possible
# before training anything.
participants = sorted(windows["participant"].unique())
if len(participants) < 2:
    raise SystemExit(
        f"Need recordings from at least 2 participants to test on held-out people; "
        f"found {participants}."
    )
available_baselines = (
    set(zip(baselines["participant"], baselines["session"])) if not baselines.empty else set()
)
missing_baselines = sorted(
    f"{person}_{session}_seated_upright"
    for person, session in windows[["participant", "session"]].drop_duplicates().itertuples(index=False)
    if (person, session) not in available_baselines
)
if missing_baselines:
    raise SystemExit(
        "Calibration needs a seated upright recording in every session:\n  "
        + "\n  ".join(missing_baselines)
    )


def calibrated_features(data):
    """Subtract the session's upright baseline from the mean features.

    The baseline is the first 10 seconds of seated_upright in the same
    session, as a live system would ask the wearer to sit upright at startup.
    Those windows are already removed from testing, but the rest of the
    upright recording is the same continuous hold, so calibrated upright
    scores are optimistic. The uncalibrated results have no such advantage.
    """
    keys = data[["participant", "session"]]
    matched = keys.merge(baselines, on=["participant", "session"], how="left")

    if matched[MEAN_COLUMNS].isna().any().any():
        raise ValueError("A window has no upright baseline from its session")

    features = data[FEATURE_COLUMNS].to_numpy(copy=True)
    features[:, : len(MEAN_COLUMNS)] -= matched[MEAN_COLUMNS].to_numpy()
    return features


def evaluate(build_model, features, data, class_map, seed):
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

        model = build_model(seed)
        model.fit(features[train], labels[train].to_numpy())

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


def tech_neck_behavior(build_model, features, data, class_map):
    """Share of held-out seated tech neck windows given each class."""
    labels = data["posture"].map(class_map)
    in_task = labels.notna().to_numpy()
    tech_neck = (data["posture"] == "seated_tech_neck").to_numpy()
    rows = []

    for person in sorted(data["participant"].unique()):
        held_out = (data["participant"] == person).to_numpy()
        train = in_task & ~held_out
        if not (tech_neck & held_out).any():
            continue
        predictions = []

        for seed in SEEDS:
            model = build_model(seed)
            model.fit(features[train], labels[train].to_numpy())
            predictions.extend(model.predict(features[tech_neck & held_out]))

        shares = pd.Series(predictions).value_counts(normalize=True)
        rows.append({"held_out": person, **shares.round(3).to_dict()})

    return pd.DataFrame(rows).fillna(0)


def style_heatmap_axes(ax, x_labels, y_labels):
    ax.set_xticks(np.arange(len(x_labels)) + 0.5, x_labels, rotation=30, ha="right")
    ax.set_yticks(np.arange(len(y_labels)) + 0.5, y_labels)
    ax.tick_params(length=0, colors="#0b0b0b")
    ax.set_aspect("equal")
    ax.invert_yaxis()
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_cells(ax, values, text_format, vmin=0.0):
    ax.pcolormesh(values, cmap=HEATMAP_COLORS, vmin=vmin, vmax=1,
                  edgecolors="#fcfcfb", linewidth=2)
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            darkness = (values[row, col] - vmin) / (1 - vmin)
            ink = "white" if darkness > 0.55 else "#0b0b0b"
            ax.text(col + 0.5, row + 0.5, format(values[row, col], text_format),
                    ha="center", va="center", color=ink, fontsize=11)


def save_confusion_figure(true, pred, task, path):
    """Sequential one-hue heatmap, labelled with row percentages."""
    classes = sorted(set(true))
    counts = confusion_matrix(true, pred, labels=classes)
    shares = counts / counts.sum(axis=1, keepdims=True)

    size = max(5, 1.5 + 1.15 * len(classes))
    fig, ax = plt.subplots(figsize=(size, size), facecolor="#fcfcfb")
    draw_cells(ax, shares, ".0%")
    style_heatmap_axes(ax, classes, classes)
    ax.set_xlabel("Predicted", color="#52514e")
    ax.set_ylabel("Actual", color="#52514e")

    title = task.replace("_", " ").capitalize()
    ax.set_title(title + "\nRandom forest, held-out people, calibrated",
                 color="#0b0b0b", fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def save_comparison_figure(summary, path):
    """Mean accuracy for every model and task, one panel per calibration."""
    task_names = [t.replace("_", " ") for t in TASKS]
    model_names = [m.replace("_", " ") for m in MODELS]
    panels = [("none", "No calibration"), ("upright_baseline", "Calibrated")]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), facecolor="#fcfcfb")

    for ax, (calibration, panel_title) in zip(axes, panels):
        grid = (
            summary[summary["calibration"] == calibration]
            .pivot(index="model", columns="task", values="accuracy_mean")
            .reindex(index=list(MODELS), columns=list(TASKS))
            .to_numpy(dtype=float)
        )
        # The color scale starts at 0.5 so differences between models show.
        draw_cells(ax, grid, ".2f", vmin=0.5)
        style_heatmap_axes(ax, task_names, model_names)
        ax.set_aspect("auto")
        ax.set_title(panel_title, color="#0b0b0b", fontsize=11, loc="left")

    axes[1].tick_params(labelleft=False)
    fig.suptitle("Accuracy on held-out people", x=0.01, ha="left",
                 color="#0b0b0b", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


CALIBRATIONS = {
    "none": windows[FEATURE_COLUMNS].to_numpy(),
    "upright_baseline": calibrated_features(windows),
}

fold_rows = []

for model_name, (build_model, seeds) in MODELS.items():
    print(f"Evaluating {model_name}")

    for task, class_map in TASKS.items():
        for calibration, features in CALIBRATIONS.items():
            all_true = []
            all_pred = []

            for seed in seeds:
                folds, true, pred = evaluate(
                    build_model, features, windows, class_map, seed
                )
                for fold in folds:
                    fold.update(model=model_name, task=task, calibration=calibration)
                fold_rows.extend(folds)
                all_true.extend(true)
                all_pred.extend(pred)

            if (
                model_name == REFERENCE_MODEL
                and calibration == "upright_baseline"
                and task in FIGURE_TASKS
            ):
                save_confusion_figure(
                    all_true, all_pred, task, RESULTS_DIR / f"confusion_{task}.png"
                )

fold_metrics = pd.DataFrame(fold_rows)

# Average seeds within each person first, so the min and max reflect
# differences between people rather than between random seeds.
per_person = (
    fold_metrics
    .groupby(["model", "task", "calibration", "held_out"], as_index=False)
    [["accuracy", "macro_f1", "majority_baseline_accuracy"]]
    .mean()
)
summary = (
    per_person
    .groupby(["model", "task", "calibration"], as_index=False)
    .agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_worst_person=("accuracy", "min"),
        accuracy_best_person=("accuracy", "max"),
        macro_f1_mean=("macro_f1", "mean"),
        majority_baseline_accuracy=("majority_baseline_accuracy", "mean"),
    )
)
summary["model"] = pd.Categorical(summary["model"], categories=list(MODELS))
summary["task"] = pd.Categorical(summary["task"], categories=list(TASKS))
summary = summary.sort_values(["task", "calibration", "model"]).round(3)
summary["model"] = summary["model"].astype(str)
summary["task"] = summary["task"].astype(str)

fold_metrics.to_csv(RESULTS_DIR / "baseline_fold_metrics.csv", index=False)
summary.to_csv(RESULTS_DIR / "baseline_metrics.csv", index=False)
save_comparison_figure(summary, RESULTS_DIR / "model_comparison.png")

behavior = tech_neck_behavior(
    MODELS[REFERENCE_MODEL][0],
    CALIBRATIONS["upright_baseline"],
    windows,
    TASKS["seated_3_postures"],
)
behavior.to_csv(RESULTS_DIR / "tech_neck_behavior.csv", index=False)

print(summary.to_string(index=False))
print("\nHeld-out seated tech neck, as classified by the 3-posture model:")
print(behavior.to_string(index=False))
print(f"\nSaved to {RESULTS_DIR}")
