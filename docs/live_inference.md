# Live Inference: Using the Posture Model

This document explains how to run the posture model on live data from the phone app, what goes in and what comes out, and how well it works on people it hasn't seen.

The model is a first live version, built from the baseline in [baseline_pipeline.md](baseline_pipeline.md). Its known weak spots are listed under [Limitations](#limitations).

## Summary

- [live_predictor.py](../analysis/live_predictor.py) takes the app's brace and headphone samples as they arrive and returns a label twice a second: `upright`, `slouch`, `forward_lean`, `tech_neck`, `standing` or `moving`.
- The wearer sits upright for 10 seconds at startup to calibrate.
- The predictor computes exactly the features the model was trained on. Replaying all 102 app recordings, in the order the phone received the samples, gives identical windows with differences of about 10⁻¹⁴.
- On people it hasn't seen, streamed like a live session, it gets the seated posture right 82% of the time. Standing is the weak spot: it's recognised only 42% of the time, and otherwise read as seated.
- A prediction takes about 10–15 ms on a laptop, and the model file is 1.3 MB.

## How the model works

The predictor works in two stages, each a random forest on 2-second windows:

1. **Activity:** seated, standing or moving, from the raw features. No calibration, because subtracting a seated baseline removes the tilt that separates sitting from standing.
2. **Seated posture:** upright, slouch, forward lean or tech neck. This stage only runs when stage 1 says seated, and it uses features calibrated against the wearer's upright baseline.

Every 0.5 s it takes the last 2 seconds of samples and computes the mean and standard deviation of 23 channels (12 brace, 11 AirPods). The reported label is a majority vote over the last 3 predictions, to stop it flickering.

The model is trained on the 7 Bluetooth participants (P07–P13), because the live system uses the same setup. Including the USB participants made it worse; see [Results](#results).

## Using it

From the `analysis/` folder (or with it on the Python path):

```python
from live_predictor import PosturePredictor

predictor = PosturePredictor.from_file("models/posture_live.joblib")
predictor.start_calibration()          # tell the wearer to sit upright for 10 s

# For every sample the app delivers, in the order it arrives:
predictor.add_brace(timestamp_ms, brace_sample)          # brace stream
predictor.add_headphone(timestamp_ms, headphone_sample)  # AirPods stream

result = predictor.poll()   # a new result every 0.5 s of data, otherwise None
```

| Method | What it does |
|---|---|
| `start_calibration()` | Averages the next 10 s as the upright baseline. Call it at startup, and again whenever the wearer refits the brace. |
| `add_brace(t, sample)` / `add_headphone(t, sample)` | Adds one sample from each stream. |
| `poll()` | Returns a result once 0.5 s of new data has arrived since the last one, otherwise `None`. |
| `predict()` | Returns a result for the latest 2 seconds right away. |
| `flush()` | Pairs any brace samples still waiting for a headphone partner. Call it when a stream ends. |
| `reset()` | Forgets everything, including the calibration. |

`PosturePredictor(bundle, smoothing=3, hop_ms=500)` sets how many predictions vote on the label and how often it predicts.

## Input format

Field names are the ones in the app's recorded CSVs (`data/P07_Data/…`).

**Brace sample:** a mapping with these 12 fields.

| Field | Unit |
|---|---|
| `ax_upper`, `ay_upper`, `az_upper`, `ax_lower`, `ay_lower`, `az_lower` | g |
| `gx_upper`, `gy_upper`, `gz_upper`, `gx_lower`, `gy_lower`, `gz_lower` | deg/s |

**Headphone sample:** a mapping with these 11 fields. Extra fields such as `yaw_rad` are ignored.

| Field | Unit |
|---|---|
| `pitch_rad`, `roll_rad` | rad |
| `rotation_x`, `rotation_y`, `rotation_z` | rad/s |
| `user_acc_x`, `user_acc_y`, `user_acc_z` | as the app gives them |
| `gravity_x`, `gravity_y`, `gravity_z` | g (converted to m/s² inside) |

**Timestamps:** `timestamp_ms` from the app. Both streams must use the same clock, as the app's recordings do. Each stream must be in time order, but the two can be interleaved in any order: over Bluetooth, brace samples arrive in bursts after headphone samples from the same moment, and the predictor handles that.

Each brace sample is paired with the nearest headphone sample within 15 ms. A brace sample with no partner is dropped, as in the training data.

## Output format

`poll()` and `predict()` return a dictionary:

| Key | Meaning |
|---|---|
| `time_ms` | App time of the newest sample in the window |
| `status` | `ok`, `calibrating`, `needs_calibration` or `insufficient_data` |
| `label` | What to show the user: the smoothed label, or `None` if there isn't enough data |
| `raw_label` | This window's label before smoothing |
| `activity`, `activity_confidence` | `seated`, `standing` or `moving`, and the model's probability for it (0–1) |
| `posture`, `posture_confidence` | Seated posture and its probability, when seated and calibrated, otherwise `None` |
| `calibration_progress` | 0–1 during calibration, 1 once done |

| Status | When | `label` |
|---|---|---|
| `ok` | Normal operation | Posture when seated, otherwise `standing` or `moving` |
| `calibrating` | During the 10 s calibration, when seated | `seated` |
| `needs_calibration` | Seated, but `start_calibration()` was never called | `seated` |
| `insufficient_data` | The last 2 s have fewer than 50 paired samples, or a gap over 250 ms | `None` |

Example:

```python
{"time_ms": 61234.5, "status": "ok", "label": "tech_neck", "raw_label": "tech_neck",
 "activity": "seated", "activity_confidence": 0.89,
 "posture": "tech_neck", "posture_confidence": 0.78, "calibration_progress": 1.0}
```

The labels are `upright`, `slouch`, `forward_lean`, `tech_neck`, `standing`, `moving`, plus `seated` before calibration.

## Running it from a webapp

The predictor is Python. Two ways to connect it:

- **Python backend:** the phone or browser streams samples to a small server, for example FastAPI with a WebSocket, which holds one `PosturePredictor` per user and sends results back. The model file can be used as it is.
- **In the browser or on the phone:** the random forests can be exported, for example to ONNX with `skl2onnx`, and the window and pairing logic rewritten. The replay check would then need repeating against the rewritten version.

## Rebuilding the model

```bash
python analysis/02_preprocessing_data.py
python analysis/04_extract_features.py
python analysis/06_train_live_model.py     # writes models/posture_live.joblib
python analysis/07_replay_check.py         # checks it (about 3 minutes)
```

`06_train_live_model.py --training all` includes the USB participants. The class list is `POSTURE_CLASSES` in [live_model.py](../analysis/live_model.py).

The model file records the window rules, sensor channels and scikit-learn version it was trained with. The predictor refuses a file whose window rules or channels don't match the code.

## Results

**File:** [07_replay_check.py](../analysis/07_replay_check.py)

### Check 1: the predictor computes the training features

Every app recording (102 of them, P07–P13) is streamed through the predictor one sample at a time, and its windows are compared with the ones the model was trained on. This is done twice: in timestamp order, and in the order the phone actually received the samples.

| Order | Windows in training | Windows from the predictor | Mismatched | Largest difference |
|---|---|---|---|---|
| Timestamp | 2,942 | 2,942 | 0 | 7 × 10⁻¹⁵ |
| Phone arrival | 2,942 | 2,942 | 0 | 7 × 10⁻¹⁵ |

The calibration baselines also match (largest difference 9 × 10⁻¹⁵). This check caught a real bug, now fixed: in arrival order, brace samples were losing their headphone partners.

### Check 2: accuracy on people the model hasn't seen

For each Bluetooth participant, a model is trained without them. Their recordings are joined into one continuous session starting with seated upright, whose first 10 s calibrate the predictor, followed by their other recordings in random order. It predicts every 0.5 s, as live.

Accuracy counts predictions at least 2 s after each switch, so every window holds a single posture. Results with 3-prediction smoothing:

| Trained on | Seated posture (4 classes) | Activity | All reported labels | Label changes per minute | Delay after a switch, median / 90th percentile |
|---|---|---|---|---|---|
| **6 other Bluetooth participants** | **0.82** | 0.85 | 0.69 | 7.1 | 2.1 s / 6.7 s |
| All 12 others (USB included) | 0.71 | 0.85 | 0.64 | 9.3 | 2.0 s / 7.9 s |

How often each class is reported correctly (Bluetooth training, 3-prediction smoothing):

| Upright | Slouch | Forward lean | Tech neck | Standing | Moving |
|---|---|---|---|---|---|
| 88% | 73% | 92% | 75% | 42% | 99% |

**What this shows:**

- **Training on matching data beats more data.** Leaving out the 6 USB participants raises seated posture accuracy from 0.71 to 0.82 and every posture class improves. Something differs systematically between the two setups, possibly AirPods conventions between Sensor Logger and the app, or how the brace was worn. Finding it could let the USB data help instead of hurt.
- **Standing is mostly missed.** The back stays vertical both when sitting upright and when standing, so the back sensors see almost the same tilt. Per person, standing is recognised from 12% to 72% of the time.
- **Smoothing trades steadiness for delay.** Without smoothing the label changes 9.8 times a minute; voting over 3 predictions brings that to 7.1 with the same accuracy and almost no extra delay. Voting over 9 brings it to 4.3, but the 90th-percentile delay grows from 6 to 15 s. In this test the true posture changes about once a minute, so most changes are still errors.

Full tables: [replay_summary.csv](../results/replay_summary.csv) (every training set and smoothing option), [replay_predictions.csv](../results/replay_predictions.csv) (every prediction) and [replay_feature_check.csv](../results/replay_feature_check.csv) (check 1 per recording).

## Limitations

- **Standing is detected less than half the time.** People standing will often get a seated posture label instead.
- **Calibrated upright is optimistic.** In check 2, the upright windows come from the same hold as the calibration, as in the baseline. A real session would calibrate, then return to upright later after moving.
- **Other seated postures get one of the 4 labels.** Reclined, leaning, twisting and neck movements weren't trained on as their own classes.
- **7 training participants, one session each.** The brace was never refitted between recordings, so a shifted brace isn't tested.
- **Joined recordings aren't real transitions.** The switches in check 2 are instant cuts between recordings, so the delay figures leave out the time a person takes to change posture.
- **Missing data:** P10's seated slouch isn't in training, because its files are named `P10_s1_seated_slouch 2.csv` (and so on) and weren't converted. P11 seated lean right and P12 standing tech neck have no headphone file.
