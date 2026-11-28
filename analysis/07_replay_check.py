"""Replay the phone app recordings through the live predictor.

Usage:
    python analysis/07_replay_check.py                    # both checks (about 15 minutes)
    python analysis/07_replay_check.py --features-only    # check 1 only

Input:  data/P07_Data ... data/P13_data (raw app recordings: brace, headphone)
        data/processed/window_features.csv, session_baselines.csv
Output: results/replay_feature_check.csv   (check 1, per recording)
        results/replay_predictions.csv     (check 2, every prediction)
        results/replay_summary.csv         (check 2, by smoothing and training set)

Check 1, same features: every raw app recording is streamed sample by sample
through PosturePredictor, and its windows are compared with the ones the
model was trained on (from data/combined via 02 and 04). They should match
to floating-point precision.

Check 2, live-style accuracy: for each Bluetooth participant (the setup the
live system uses), a model is trained without them. Their recordings are
joined into one continuous stream, starting with seated_upright, whose first
10 seconds calibrate the predictor. A prediction is made every 0.5 s, as
live. Two training sets are compared: all 12 other participants, and only
the 6 other Bluetooth ones.
"""

import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

import features
from data_sources import parse_filename
from live_model import POSTURE_CLASSES, train_bundle
from live_predictor import BRACE_FIELDS, PosturePredictor, majority_vote

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
APP_PARTICIPANTS = ["P07", "P08", "P09", "P10", "P11", "P12", "P13"]
SMOOTHING_OPTIONS = [1, 3, 5, 7, 9]
HOP_MS = 500

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--features-only", action="store_true", help="run check 1 only")
args = parser.parse_args()

windows = pd.read_csv(PROCESSED_DIR / "window_features.csv")
baselines = pd.read_csv(PROCESSED_DIR / "session_baselines.csv")
MEAN_COLUMNS = [c for c in windows.columns if c.startswith("mean_")]
FEATURE_COLUMNS = MEAN_COLUMNS + [c for c in windows.columns if c.startswith("std_")]
SENSOR_COLUMNS = [c[len("mean_"):] for c in MEAN_COLUMNS]


def app_recordings(participant):
    """Brace files that were converted for training: named like the
    training recordings and with a headphone file. Others were never
    converted ('P10_s1_seated_slouch 2.csv' for its name; P11 seated_lean_right
    and P12 standing_tech_neck have no headphone file)."""
    folder = next(ROOT.glob(f"data/{participant}_[Dd]ata"))
    return sorted(
        p for p in folder.glob(f"{participant}_*.csv")
        if not p.stem.endswith(("_headphone", "_metadata"))
        and re.fullmatch(r"P\d+_s\d+_[a-z_]+", p.stem)
        and p.with_name(p.stem + "_headphone.csv").exists()
    )


def load_events(brace_file, offset_ms=0.0, overlap_only=False, order="time"):
    """Both streams of one app recording as a single list of
    (time_ms, kind, sample).

    order="time": sorted by sample time. order="arrival": in the order the
    phone received them, as live; brace samples come in Bluetooth bursts.
    overlap_only keeps just the span where both streams have data, so
    recordings can be joined without a gap: the headphone stream usually
    runs a few hundred ms past the brace one."""
    brace = pd.read_csv(brace_file)
    head = pd.read_csv(brace_file.with_name(brace_file.stem + "_headphone.csv"))
    if overlap_only:
        start = max(brace["timestamp_ms"].min(), head["timestamp_ms"].min())
        end = min(brace["timestamp_ms"].max(), head["timestamp_ms"].max())
        brace = brace[brace["timestamp_ms"].between(start, end)]
        head = head[head["timestamp_ms"].between(start, end)]
    head_fields = list(features.HEADPHONE_FIELDS)
    events = [(r, t + offset_ms, "brace", row) for r, t, row in
              zip(brace["phone_receive_time_s"], brace["timestamp_ms"],
                  brace[BRACE_FIELDS].to_dict("records"))]
    events += [(r, t + offset_ms, "head", row) for r, t, row in
               zip(head["phone_receive_time_s"], head["timestamp_ms"],
                   head[head_fields].to_dict("records"))]
    if order == "arrival":
        # Stable sort keeps each stream's own order for equal receive times
        events.sort(key=lambda e: e[0])
    else:
        events.sort(key=lambda e: (e[1], e[2] == "brace"))
    return [e[1:] for e in events]


def feed(predictor, event):
    time_ms, kind, sample = event
    if kind == "brace":
        predictor.add_brace(time_ms, sample)
    else:
        predictor.add_headphone(time_ms, sample)


# ----------------------------------------------------------------------
# Check 1: the same features as training
# ----------------------------------------------------------------------

def replay_aligned_windows(brace_file, order):
    """Stream one recording and cut windows exactly as 04 does: back to
    back from the first paired sample, keeping a window once a later sample
    shows it has ended."""
    predictor = PosturePredictor(sensor_columns=SENSOR_COLUMNS)
    predictor.start_calibration()
    rows = {}
    next_index = 0

    def collect_finished():
        nonlocal next_index
        while predictor._times and predictor._times[-1] >= (next_index + 1) * features.WINDOW_MS:
            start = next_index * features.WINDOW_MS
            vector = predictor.window_features(start, start + features.WINDOW_MS)
            if vector is not None:
                rows[next_index * features.WINDOW_SECONDS] = vector
            next_index += 1

    for event in load_events(brace_file, order=order):
        feed(predictor, event)
        collect_finished()
    predictor.flush()
    collect_finished()
    # A recording shorter than the baseline period never finishes calibrating
    baseline = predictor.baseline
    if baseline is None and predictor._calibration_values:
        baseline = np.mean(predictor._calibration_values, axis=0)
    return rows, baseline


def check_features():
    report = []
    for participant in APP_PARTICIPANTS:
        for brace_file, order in [(f, o) for f in app_recordings(participant)
                                  for o in ("time", "arrival")]:
            recording_id = brace_file.stem
            replayed, baseline = replay_aligned_windows(brace_file, order)
            trained = windows[windows["recording_id"] == recording_id].set_index("window_start_s")

            common = sorted(set(replayed) & set(trained.index))
            difference = max(
                (np.abs(replayed[s] - trained.loc[s, FEATURE_COLUMNS].to_numpy(dtype=float)).max()
                 for s in common),
                default=np.nan,
            )
            row = {
                "recording_id": recording_id,
                "order": order,
                "training_windows": len(trained),
                "replayed_windows": len(replayed),
                "only_in_training": len(set(trained.index) - set(replayed)),
                "only_in_replay": len(set(replayed) - set(trained.index)),
                "max_feature_difference": difference,
            }
            if recording_id.endswith("_seated_upright"):
                person, session, _ = parse_filename(brace_file)
                stored = baselines[(baselines["participant"] == person) & (baselines["session"] == session)]
                row["max_baseline_difference"] = np.abs(
                    baseline - stored[MEAN_COLUMNS].to_numpy(dtype=float)[0]
                ).max()
            report.append(row)
        print(f"Check 1: {participant} replayed")

    report = pd.DataFrame(report)
    report.to_csv(RESULTS_DIR / "replay_feature_check.csv", index=False)

    print("\nCHECK 1: SAME FEATURES AS TRAINING")
    print("time: samples fed in timestamp order. arrival: in the order the phone received them.")
    print(report.groupby("order").agg(
        recordings=("recording_id", "size"),
        training_windows=("training_windows", "sum"),
        replayed_windows=("replayed_windows", "sum"),
        only_in_training=("only_in_training", "sum"),
        only_in_replay=("only_in_replay", "sum"),
        max_feature_difference=("max_feature_difference", "max"),
        max_baseline_difference=("max_baseline_difference", "max"),
    ).to_string())
    mismatched = report[(report["only_in_training"] > 0) | (report["only_in_replay"] > 0)
                        | (report["max_feature_difference"] > 1e-9)]
    if not mismatched.empty:
        print("\nRecordings that don't match:")
        print(mismatched.to_string(index=False))
    return report


# ----------------------------------------------------------------------
# Check 2: live-style accuracy on held-out people
# ----------------------------------------------------------------------

def final_label(posture):
    """What the live system should report for a recording's posture.
    None for seated postures it has no class for."""
    if posture in POSTURE_CLASSES:
        return POSTURE_CLASSES[posture]
    if posture.startswith("standing"):
        return "standing"
    if posture == "sit_to_stand":
        return "moving"
    return None


def activity_truth(posture):
    if posture.startswith(("seated", "neck")):
        return "seated"
    if posture.startswith("standing"):
        return "standing"
    return "moving"


def two_stage(bundle, feature_rows, baseline, calibrated):
    """Batch version of PosturePredictor.predict's raw label. calibrated:
    which rows came after calibration finished; before it, a seated window
    is reported as just 'seated'."""
    activity = bundle["activity_model"].predict(feature_rows)
    labels = activity.astype(object)
    seated = (activity == "seated") & calibrated
    if seated.any():
        calibrated = feature_rows[seated].copy()
        calibrated[:, : len(baseline)] -= baseline
        labels[seated] = bundle["posture_model"].predict(calibrated)
    return labels


def stream_participant(participant, bundle, rng):
    """One continuous session: seated_upright first (calibration), then the
    other recordings in random order."""
    files = app_recordings(participant)
    upright = [f for f in files if f.stem.endswith("_seated_upright")]
    others = [f for f in files if f not in upright]
    order = upright + list(rng.permutation(others))

    predictor = PosturePredictor(bundle, smoothing=1, hop_ms=HOP_MS)
    predictor.start_calibration()
    rows = []
    vectors = []
    offset = 0.0
    session_start = None
    predict_seconds = []

    for brace_file in order:
        posture = parse_filename(brace_file)[2]
        events = load_events(brace_file, overlap_only=True, order="arrival")
        # Shift so this recording starts 20 ms after the previous one ended
        first_time = min(e[0] for e in events)
        shift = offset - first_time + (20.0 if session_start is not None else 0.0)
        recording_start = first_time + shift
        if session_start is None:
            session_start = recording_start

        for time_ms, kind, sample in events:
            feed(predictor, (time_ms + shift, kind, sample))
            started = time.perf_counter()
            result = predictor.poll()
            if result is None:
                continue
            predict_seconds.append(time.perf_counter() - started)
            vector = predictor.latest_window_features()
            vectors.append(vector)
            rows.append({
                "participant": participant,
                "posture": posture,
                "session_s": (result["time_ms"] - session_start) / 1000,
                "since_switch_s": (result["time_ms"] - recording_start) / 1000,
                "status": result["status"],
                "raw_label": result["raw_label"],
                "activity": result["activity"],
            })
        offset = max(e[0] for e in events) + shift

    return pd.DataFrame(rows), vectors, predictor.baseline, float(np.mean(predict_seconds))


def smooth(raw_labels, statuses, n):
    """Same smoothing as PosturePredictor: majority of the last n raw
    labels, starting again after insufficient data."""
    history = []
    out = []
    for label, status in zip(raw_labels, statuses):
        if status == "insufficient_data":
            history = []
            out.append(None)
            continue
        history = (history + [label])[-n:]
        out.append(majority_vote(history))
    return out


def summarize(predictions):
    """Accuracy and delay for every training set and smoothing option."""
    rows = []
    per_class = []
    for (training, n), group in predictions.groupby(["training", "smoothing"]):
        group = group[group["scored"]]
        steady = group[group["since_switch_s"] >= features.WINDOW_SECONDS]
        has_class = steady["truth"].notna()

        # Delay: from each switch until the reported label is first right
        delays = []
        never = 0
        for (person, posture), recording in group.groupby(["participant", "posture"]):
            truth = recording["truth"].iloc[0]
            if truth is None or recording["since_switch_s"].min() > 1:
                continue  # unscored class, or the calibration recording
            right = recording[recording["label"] == truth]
            if right.empty:
                never += 1
            else:
                delays.append(right["since_switch_s"].iloc[0])

        rows.append({
            "training": training,
            "smoothing": n,
            "activity_accuracy": (steady["activity"] == steady["activity_truth"]).mean(),
            "label_accuracy": (steady.loc[has_class, "label"] == steady.loc[has_class, "truth"]).mean(),
            "seated_posture_accuracy": (
                steady.loc[steady["truth"].isin(POSTURE_CLASSES.values()), "label"]
                == steady.loc[steady["truth"].isin(POSTURE_CLASSES.values()), "truth"]
            ).mean(),
            "label_accuracy_without_upright": (
                steady.loc[has_class & (steady["truth"] != "upright"), "label"]
                == steady.loc[has_class & (steady["truth"] != "upright"), "truth"]
            ).mean(),
            "label_changes_per_minute": (
                (group["label"] != group.groupby("participant")["label"].shift()).sum()
                / (len(group) * HOP_MS / 60000)
            ),
            "median_delay_s": np.median(delays) if delays else np.nan,
            "p90_delay_s": np.percentile(delays, 90) if delays else np.nan,
            "switches_never_right": never,
        })
        for truth, part in steady[has_class].groupby("truth"):
            per_class.append({"training": training, "smoothing": n, "class": truth,
                              "recall": (part["label"] == truth).mean()})
    return pd.DataFrame(rows), pd.DataFrame(per_class)


def check_live_accuracy():
    all_predictions = []
    for participant in APP_PARTICIPANTS:
        others = windows[windows["participant"] != participant]
        bundles = {
            "all_12_others": train_bundle(others, baselines),
            "6_other_bluetooth": train_bundle(others[others["participant"].isin(APP_PARTICIPANTS)], baselines),
        }
        rng = np.random.default_rng(int(participant[1:]))
        stream, vectors, baseline, predict_s = stream_participant(participant, bundles["all_12_others"], rng)

        ok = (stream["status"] != "insufficient_data").to_numpy()
        matrix = np.array([v for v in vectors if v is not None])
        for training, bundle in bundles.items():
            raw = stream["raw_label"].to_numpy(dtype=object).copy()
            calibrated = (stream.loc[ok, "status"] == "ok").to_numpy()
            raw[ok] = two_stage(bundle, matrix, baseline, calibrated)
            if training == "all_12_others":
                # The batch path must agree with the streaming predictor
                agree = (raw[ok] == stream.loc[ok, "raw_label"].to_numpy()).mean()
                assert agree == 1.0, f"{participant}: batch and streaming disagree on {1 - agree:.1%}"
            for n in SMOOTHING_OPTIONS:
                labelled = stream.copy()
                labelled["raw_label"] = raw
                labelled["label"] = smooth(raw, stream["status"], n)
                labelled["training"] = training
                labelled["smoothing"] = n
                all_predictions.append(labelled)
        print(f"Check 2: {participant} streamed ({len(stream)} predictions, "
              f"{predict_s * 1000:.1f} ms per prediction)")

    predictions = pd.concat(all_predictions, ignore_index=True)
    predictions["truth"] = predictions["posture"].map(final_label)
    predictions["activity_truth"] = predictions["posture"].map(activity_truth)
    # Not scored: windows overlapping the calibration period, and moments
    # without enough data to predict
    window_start = predictions["session_s"] - features.WINDOW_SECONDS
    predictions["scored"] = (window_start >= features.BASELINE_SECONDS) & (
        predictions["status"] != "insufficient_data")
    predictions.to_csv(RESULTS_DIR / "replay_predictions.csv", index=False)

    summary, per_class = summarize(predictions)
    summary.round(3).to_csv(RESULTS_DIR / "replay_summary.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nCHECK 2: LIVE-STYLE ACCURACY ON HELD-OUT BLUETOOTH PARTICIPANTS")
    print("Accuracy counts predictions at least 2 s after a switch, so each window holds one posture.")
    print(summary.round(3).to_string(index=False))
    print("\nRecall by class:")
    print(per_class.pivot_table(index=["training", "smoothing"], columns="class", values="recall")
          .round(2).to_string())
    unsure = predictions[predictions["scored"]]
    print(f"\nPredictions with insufficient data: "
          f"{(predictions['status'] == 'insufficient_data').mean():.1%}")
    return summary


RESULTS_DIR.mkdir(parents=True, exist_ok=True)
check_features()
if not args.features_only:
    check_live_accuracy()
print(f"\nSaved to {RESULTS_DIR}")
