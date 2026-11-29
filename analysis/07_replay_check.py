"""Replay the phone app recordings through the live predictor.

Usage:
    python analysis/07_replay_check.py                    # both checks (about 10 minutes)
    python analysis/07_replay_check.py --features-only    # check 1 only

Input:  data/P07_Data ... data/P13_data (raw app recordings: brace, headphone)
        data/processed/window_features.csv, session_baselines.csv
Output: results/replay_feature_check.csv   (check 1, per recording)
        results/replay_predictions.csv     (check 2, every prediction)
        results/replay_summary.csv         (check 2, by model and smoothing)
        results/replay_transitions.csv     (check 2, every detected rise or drop of the head)

Check 1, same features: every raw app recording is streamed sample by sample
through PosturePredictor, and its windows are compared with the ones the
model was trained on (from data/combined via 02 and 04). They should match
to floating-point precision.

Check 2, live-style accuracy: for each Bluetooth participant (the setup the
live system uses), a model is trained without them. Their recordings are
joined into one continuous stream: seated_upright first, whose first 10
seconds calibrate the predictor, the other holds in random order, and
sit_to_stand last. Wherever the stream goes from sitting to standing or back,
one real transition cut from their own sit_to_stand recording is put in
between, so the predictor's sit/stand tracking can be tested. A prediction
is made every 0.5 s, as live. Compared: models trained on the 6 other
Bluetooth participants (with and without transition tracking) and on all 12
other participants.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import features
from data_sources import parse_filename
from live_model import POSTURE_CLASSES, train_bundle
from live_predictor import PosturePredictor, majority_vote
from replay_sessions import APP_PARTICIPANTS, activity_truth, app_recordings, feed, load_events, session_plan

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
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
    if posture in ("sit_to_stand", "stand_up", "sit_down"):
        return "moving"
    return None


def stream_session(participant, plan, bundle, track_transitions):
    """Stream a planned session through the predictor, predicting every
    hop as live. Returns one row per prediction."""
    predictor = PosturePredictor(bundle, smoothing=1, hop_ms=HOP_MS, track_transitions=track_transitions)
    predictor.start_calibration()
    rows = []
    offset = 0.0
    session_start = None
    predict_seconds = []
    segments = []

    for segment, (posture, events) in enumerate(plan):
        # Shift so this part starts 20 ms after the previous one ended
        first_time = min(e[0] for e in events)
        shift = offset - first_time + (20.0 if session_start is not None else 0.0)
        segment_start = first_time + shift
        if session_start is None:
            session_start = segment_start
        segments.append((segment_start, posture))

        for time_ms, kind, sample in events:
            feed(predictor, (time_ms + shift, kind, sample))
            started = time.perf_counter()
            result = predictor.poll()
            if result is None:
                continue
            predict_seconds.append(time.perf_counter() - started)
            rows.append({
                "participant": participant,
                "segment": segment,
                "posture": posture,
                "session_s": (result["time_ms"] - session_start) / 1000,
                "since_switch_s": (result["time_ms"] - segment_start) / 1000,
                "status": result["status"],
                "raw_label": result["raw_label"],
                "activity": result["activity"],
                "position": result["position"],
            })
        offset = max(e[0] for e in events) + shift

    # Which part of the session each accepted transition fell in
    starts = np.array([s for s, _ in segments])
    detections = []
    for found in predictor.transitions:
        segment = int(np.searchsorted(starts, found["time_ms"], side="right") - 1)
        detections.append({**found, "participant": participant, "segment": segment,
                           "posture": segments[segment][1]})
    return pd.DataFrame(rows), detections, predictor.fallback_switches, float(np.mean(predict_seconds))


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
    """Accuracy and delay for every model and smoothing option."""
    rows = []
    per_class = []
    for (model, n), group in predictions.groupby(["model", "smoothing"], sort=False):
        group = group[group["scored"]]
        steady = group[group["since_switch_s"] >= features.WINDOW_SECONDS]
        has_class = steady["truth"].notna()
        seated_classes = steady["truth"].isin(POSTURE_CLASSES.values())
        holds = steady["activity_truth"].isin(["seated", "standing"])

        # Delay: from each switch until the reported label is first right
        delays = []
        never = 0
        for _, part in group[group["truth"].notna()].groupby(["participant", "segment"]):
            truth = part["truth"].iloc[0]
            if truth == "moving" or part["since_switch_s"].min() > 1:
                continue  # transitions, or the calibration recording
            right = part[part["label"] == truth]
            if right.empty:
                never += 1
            else:
                delays.append(right["since_switch_s"].iloc[0])

        rows.append({
            "model": model,
            "smoothing": n,
            "sitting_or_standing_accuracy": (
                steady.loc[holds, "activity"] == steady.loc[holds, "activity_truth"]).mean(),
            "activity_accuracy": (steady["activity"] == steady["activity_truth"]).mean(),
            "label_accuracy": (steady.loc[has_class, "label"] == steady.loc[has_class, "truth"]).mean(),
            "seated_posture_accuracy": (
                steady.loc[seated_classes, "label"] == steady.loc[seated_classes, "truth"]).mean(),
            "label_changes_per_minute": (
                (group["label"] != group.groupby("participant")["label"].shift()).sum()
                / (len(group) * HOP_MS / 60000)
            ),
            "median_delay_s": np.median(delays) if delays else np.nan,
            "p90_delay_s": np.percentile(delays, 90) if delays else np.nan,
            "switches_never_right": never,
        })
        for truth, part in steady[has_class].groupby("truth"):
            per_class.append({"model": model, "smoothing": n, "class": truth,
                              "recall": (part["label"] == truth).mean()})
    return pd.DataFrame(rows), pd.DataFrame(per_class)


def summarize_transitions(predictions, detections):
    """How the tracked position did at each inserted transition, and how
    often a transition was accepted where there was none."""
    rows = []
    for model, group in predictions[predictions["position"].notna()].groupby("model", sort=False):
        group = group[group["smoothing"] == 1]
        found = detections[detections["model"] == model]
        clips = group[group["posture"].isin(["stand_up", "sit_down"])][["participant", "segment", "posture"]]
        clips = clips.drop_duplicates()
        right = 0
        delays = []
        for _, clip in clips.iterrows():
            target = "standing" if clip["posture"] == "stand_up" else "seated"
            # The recording after the clip, from its start
            after = group[(group["participant"] == clip["participant"])
                          & (group["segment"] == clip["segment"] + 1)]
            ok = after[after["position"] == target]
            if not after.empty and after["position"].iloc[min(len(after) - 1, 4)] == target:
                right += 1
            if not ok.empty:
                delays.append(ok["since_switch_s"].iloc[0])
        accepted = found[found["accepted"]]
        in_holds = accepted[~accepted["posture"].isin(["stand_up", "sit_down", "sit_to_stand"])]
        hold_minutes = (group["posture"].map(activity_truth) != "moving").sum() * HOP_MS / 60000
        rows.append({
            "model": model,
            "transitions": len(clips),
            "position_right_2s_after": right,
            "false_switches_in_holds": len(in_holds),
            "minutes_of_holds": round(hold_minutes, 1),
            "fallback_switches": int(group["fallback_switches"].iloc[0]),
        })
    return pd.DataFrame(rows)


def check_live_accuracy():
    all_predictions = []
    all_detections = []
    fallbacks = {}
    for participant in APP_PARTICIPANTS:
        others = windows[windows["participant"] != participant]
        bluetooth = train_bundle(others[others["participant"].isin(APP_PARTICIPANTS)], baselines)
        everyone = train_bundle(others, baselines)
        models = [
            ("6 other Bluetooth", bluetooth, True),
            ("6 other Bluetooth, no transition tracking", bluetooth, False),
            ("all 12 others", everyone, True),
        ]
        plan = session_plan(participant, np.random.default_rng(int(participant[1:])))
        for name, bundle, track in models:
            stream, detections, fallback, predict_s = stream_session(participant, plan, bundle, track)
            stream["model"] = name
            fallbacks[name] = fallbacks.get(name, 0) + fallback
            all_detections += [{**d, "model": name} for d in detections]
            for n in SMOOTHING_OPTIONS:
                labelled = stream.copy()
                labelled["label"] = smooth(stream["raw_label"], stream["status"], n)
                labelled["smoothing"] = n
                all_predictions.append(labelled)
        print(f"Check 2: {participant} streamed ({len(stream)} predictions per model, "
              f"{predict_s * 1000:.1f} ms per prediction)")

    predictions = pd.concat(all_predictions, ignore_index=True)
    predictions["truth"] = predictions["posture"].map(final_label)
    predictions["activity_truth"] = predictions["posture"].map(activity_truth)
    predictions["fallback_switches"] = predictions["model"].map(fallbacks)
    # Not scored: windows overlapping the calibration period, and moments
    # without enough data to predict
    window_start = predictions["session_s"] - features.WINDOW_SECONDS
    predictions["scored"] = (window_start >= features.BASELINE_SECONDS) & (
        predictions["status"] != "insufficient_data")
    predictions.drop(columns="fallback_switches").to_csv(RESULTS_DIR / "replay_predictions.csv", index=False)
    detections = pd.DataFrame(all_detections)
    detections.to_csv(RESULTS_DIR / "replay_transitions.csv", index=False)

    summary, per_class = summarize(predictions)
    summary.round(3).to_csv(RESULTS_DIR / "replay_summary.csv", index=False)
    transition_summary = summarize_transitions(predictions, detections)

    pd.set_option("display.width", 220)
    print("\nCHECK 2: LIVE-STYLE ACCURACY ON HELD-OUT BLUETOOTH PARTICIPANTS")
    print("Accuracy counts predictions at least 2 s after a switch, so each window holds one posture.")
    print(summary.round(3).to_string(index=False))
    print("\nRecall by class:")
    print(per_class.pivot_table(index=["model", "smoothing"], columns="class", values="recall", sort=False)
          .round(2).to_string())
    print("\nSitting/standing transitions (inserted from each person's own sit_to_stand recording):")
    print(transition_summary.to_string(index=False))
    print(f"\nPredictions with insufficient data: "
          f"{(predictions['status'] == 'insufficient_data').mean():.1%}")
    return summary


RESULTS_DIR.mkdir(parents=True, exist_ok=True)
check_features()
if not args.features_only:
    check_live_accuracy()
print(f"\nSaved to {RESULTS_DIR}")
