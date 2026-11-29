# Live Inference: Using the Posture Model

This document explains how to run the posture model on live data from the phone app, what goes in and what comes out, and how well it works on people it hasn't seen.

The model is a first live version, built from the baseline in [baseline_pipeline.md](baseline_pipeline.md). Its known weak spots are listed under [Limitations](#limitations).

## Summary

- [live_predictor.py](../analysis/live_predictor.py) takes the app's brace and headphone samples as they arrive and returns a label twice a second: `upright`, `slouch`, `forward_lean`, `tech_neck`, `standing` or `moving`.
- The wearer sits upright for 10 seconds at startup to calibrate.
- The predictor computes exactly the features the model was trained on. Replaying all 102 app recordings, in the order the phone received the samples, gives identical windows with differences of about 10⁻¹⁴.
- On people it hasn't seen, streamed like a live session, it gets the seated posture right 83% of the time and sitting versus standing right 96% of the time.
- Sitting or standing is tracked from the moment the wearer stands up or sits down, which the AirPods see as the head rising or dropping. Without this, standing was recognised only 43% of the time; with it, 83%.
- A prediction takes about 7 ms on a laptop, and the model file is 1.3 MB.

## How the model works

The predictor uses two random forests on 2-second windows, plus a tracker for sitting or standing:

1. **Activity:** seated, standing or moving, from the raw features.
2. **Sitting or standing:** tracked from transitions (below) rather than taken from step 1, unless step 1 says moving.
3. **Seated posture:** upright, slouch, forward lean or tech neck. This stage only runs when the wearer is seated, and it uses features calibrated against their upright baseline.

Every 0.5 s it takes the last 2 seconds of samples and computes the mean and standard deviation of 23 channels (12 brace, 11 AirPods). The reported label is a majority vote over the last 3 predictions, to stop it flickering.

### Sitting or standing

Standing still and sitting upright look almost the same to the back sensors, because the back is vertical in both. Window by window, step 1 mistook standing for sitting more than half the time. So the predictor tracks the transitions instead ([transitions.py](../analysis/transitions.py)):

- It assumes the wearer starts seated, since calibration is done sitting.
- When the wearer stands up, the head rises by about 0.2–0.4 m, and it drops as much when they sit down. The predictor integrates the AirPods' vertical acceleration into vertical velocity. It treats a rise or drop of at least 6 cm as a transition.
- The lower back must have moved at the same moment. Rolling the head also moves the AirPods up and down, and this check removes nearly all of those false transitions.
- A transition back the other way within 3 s isn't accepted. Straightening up after sitting down lifts the head again for a moment.
- If no transition is seen but step 1 is very sure for 30 s that the position is wrong (average standing probability above 0.85, or below 0.10), it switches anyway.

The thresholds are set from the 7 Bluetooth participants' sit_to_stand recordings, in which head height steps up and down with every repetition. 89% of the 166 repetitions were found, none in the wrong direction. In about 95 minutes of their other recordings, one false transition was found.

### Training data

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
| `reset()` | Forgets everything, including the calibration, and goes back to seated. |

`PosturePredictor(bundle, smoothing=3, hop_ms=500, track_transitions=True)` sets how many predictions vote on the label, how often it predicts, and whether sitting or standing is tracked from transitions (`False` takes it from step 1 window by window, for comparison). `predictor.position` is the current `seated` or `standing`, and `predictor.transitions` lists every rise or drop it detected.

## Input format

Field names are the ones in the app's recorded CSVs (`data/P07_Data/…`).

**Brace sample:** a mapping with these 12 fields.

| Field | Unit |
|---|---|
| `ax_upper`, `ay_upper`, `az_upper`, `ax_lower`, `ay_lower`, `az_lower` | g |
| `gx_upper`, `gy_upper`, `gz_upper`, `gx_lower`, `gy_lower`, `gz_lower` | deg/s |

**Headphone sample:** a mapping with these 11 fields. Extra fields such as `yaw_rad` are ignored. `gravity_*` and `user_acc_*` are also used to detect standing up and sitting down.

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
| `activity`, `activity_confidence` | `seated`, `standing` or `moving`, and step 1's probability for it (0–1). Seated or standing comes from the tracked position. |
| `position` | Tracked position, `seated` or `standing` (`None` with `track_transitions=False`) |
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
 "posture": "tech_neck", "posture_confidence": 0.78, "position": "seated", "calibration_progress": 1.0}
```

The labels are `upright`, `slouch`, `forward_lean`, `tech_neck`, `standing`, `moving`, plus `seated` before calibration.

## Running it in the live app

The Streamlit app in [live_detection/](../live_detection/) is connected to the predictor through [bridge.py](../live_detection/bridge.py):

```
phone app --HTTP POST /samples--> receiver (port 8765, started by the app)
                                      |
                                 LiveSession: one PosturePredictor
                                      |
                       app.py shows its latest result every second
```

```bash
pip install -r requirements.txt
streamlit run live_detection/app.py
```

Press **Start**: it resets the session and calibrates for 10 s while the wearer sits upright. **Recalibrate** repeats the calibration, for example after refitting the brace. **Save** downloads the predictions once monitoring is stopped.

### What the phone app needs to send

The phone app should POST a JSON list of samples to `http://<computer's IP>:8765/samples` every 100–200 ms, in the order it received them:

```json
[{"stream": "brace", "timestamp_ms": 1234.5, "ax_upper": -0.95, "...": "...", "gz_lower": 0.02},
 {"stream": "headphone", "timestamp_ms": 1240.1, "pitch_rad": -0.37, "...": "...", "user_acc_z": -0.002}]
```

- **Fields:** the same as in [Input format](#input-format), named as in the app's recorded CSVs.
- **Timestamps:** `timestamp_ms` must use one clock for both streams, as in the recordings.
- **Rejected samples:** a malformed sample is skipped and counted. `GET /status` shows how many, and the last error.
- **Other endpoints:** `POST /calibrate`, `POST /reset`, `GET /status` and `GET /history`.

### Testing without the phone

[replay_phone.py](../live_detection/replay_phone.py) plays a recorded participant into the receiver at the pace the phone received the samples. It uses the same kind of session as check 2, with real transitions between sitting and standing:

```bash
streamlit run live_detection/app.py              # then press Start
python live_detection/replay_phone.py P08        # in a second terminal; --speed 4 to go faster
```

A 14-minute session replayed over HTTP gave all 1,764 predictions identical to feeding the predictor directly. The saved model was trained on all 7 Bluetooth participants, so a replay shows it on someone it has seen. Check 2 is the fair test.

### How the app reports posture

- **Labels:** the app shows the smoothed `label`. Forward lean, standing and moving count as good posture; slouch and tech neck count as bad (`BAD_LABELS` in bridge.py).
- **Alert:** "Correct your posture" appears when the label was bad for at least 75% of the last 30 s of data. A share is used rather than an unbroken stretch because the label still flickers, and each flicker would restart a strict timer.
- **Connection status:** a stream shows "Not connected" when it has sent nothing for 2 s.
- **One wearer at a time:** the app runs one predictor, shared by every browser tab.

### Other ways to run it

The model can also be exported, for example to ONNX with `skl2onnx`, to run in the browser or on the phone. The window, pairing and transition logic would then need rewriting, and the replay check repeating against the rewritten version.

## Rebuilding the model

```bash
python analysis/02_preprocessing_data.py
python analysis/04_extract_features.py
python analysis/06_train_live_model.py     # writes models/posture_live.joblib
python analysis/07_replay_check.py         # checks it (about 10 minutes)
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

For each Bluetooth participant, a model is trained without them. Their recordings are joined into one continuous session:

- seated upright first, whose first 10 s calibrate the predictor;
- their other holds, in random order;
- their sit_to_stand recording last.

Wherever the session goes from sitting to standing or back, one real transition is put in between. It's cut from their own sit_to_stand recording, from the pause before one repetition to the pause after it. That gives 32 transitions across the 7 people. The predictor runs every 0.5 s, as live.

Accuracy counts predictions at least 2 s after each switch, so every window holds a single posture. Results with 3-prediction smoothing:

| Model | Sitting or standing | Seated posture (4 classes) | All reported labels | Label changes per minute | Delay after a switch, median / 90th percentile |
|---|---|---|---|---|---|
| **6 other Bluetooth participants, transition tracking** | **0.96** | **0.83** | **0.85** | 6.2 | 1.8 s / 2.7 s |
| 6 other Bluetooth participants, window by window | 0.87 | 0.82 | 0.69 | 7.3 | 2.1 s / 8.0 s |
| All 12 others (USB included), transition tracking | 0.96 | 0.80 | 0.83 | 7.4 | 1.6 s / 2.7 s |

How often each class is reported correctly (Bluetooth training, 3-prediction smoothing):

| | Upright | Slouch | Forward lean | Tech neck | Standing | Moving |
|---|---|---|---|---|---|---|
| Transition tracking | 90% | 74% | 92% | 74% | 83% | 99% |
| Window by window | 88% | 73% | 92% | 74% | 43% | 99% |

The tracked position was right 2 s after 29 of the 32 inserted transitions. In 92 minutes of holds it switched falsely once (during neck side-to-side), and the 30-second fallback switched twice.

**What this shows:**

- **Tracking transitions fixes most of standing.** Standing goes from 43% to 83%, and sitting is almost never mistaken for standing (0.6% of seated predictions). Five of the 7 people get every standing prediction right, and P12 gets 80%.
- **One person is worse off.** P09's two stand-ups were both missed, so P09 never shows as standing (0%). Window by window, P09 had been recognised best (74%; the others ranged from 11% to 67%). P09 stands up slowly, so the head's rise is too gradual for the detector, and only the forward lean at the start is seen. The 30-second fallback needs step 1 to be surer than it was for P09. Combining the two signals better is the next improvement.
- **Training on matching data beats more data.** Leaving out the 6 USB participants raises seated posture accuracy from 0.80 to 0.83. Something differs systematically between the two setups, possibly AirPods conventions between Sensor Logger and the app, or how the brace was worn. Finding it could let the USB data help instead of hurt.
- **Smoothing trades steadiness for delay.** Without smoothing the label changes 8.3 times a minute; voting over 3 predictions brings that to 6.2 with the same accuracy. Voting over 9 brings it to 4.0, but the 90th-percentile delay grows from 2.7 to 8.2 s. In this test the true posture changes about once a minute, so most changes are still errors between seated postures.

Full tables: [replay_summary.csv](../results/replay_summary.csv) (every training set and smoothing option), [replay_predictions.csv](../results/replay_predictions.csv) (every prediction) and [replay_transitions.csv](../results/replay_transitions.csv) (every detected rise or drop of the head) and [replay_feature_check.csv](../results/replay_feature_check.csv) (check 1 per recording).

## Limitations

- **A missed transition leaves the position wrong** until the next one, or until the 30-second fallback, which only switches when step 1 is very sure. Slow stand-ups (P09) are missed.
- **It assumes the wearer starts seated.** Calibrating and then standing up is fine, because that's a transition. After `reset()` while standing, the position is wrong until they sit down and stand up again, or the fallback switches.
- **The inserted transitions come from sit_to_stand repetitions,** done back to back every 2–3 s. Single, unhurried transitions in daily life may look different. Other movements were never recorded: bending to pick something up, sitting down hard, walking, climbing stairs.
- **The transition settings were chosen on the same 7 people** they're tested on. There are only a few (velocity threshold, minimum rise, gyro check, hold-off), but 29 of 32 may be slightly optimistic.
- **Calibrated upright is optimistic.** In check 2, the upright windows come from the same hold as the calibration, as in the baseline. A real session would calibrate, then return to upright later after moving.
- **Other seated postures get one of the 4 labels.** Reclined, leaning, twisting and neck movements weren't trained on as their own classes.
- **7 training participants, one session each.** The brace was never refitted between recordings, so a shifted brace isn't tested.
- **Joined recordings aren't real transitions.** The switches in check 2 are instant cuts between recordings, so the delay figures leave out the time a person takes to change posture.
- **Missing data:** P10's seated slouch isn't in training, because its files are named `P10_s1_seated_slouch 2.csv` (and so on) and weren't converted. P11 seated lean right and P12 standing tech neck have no headphone file.
