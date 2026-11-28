# Baseline Pipeline: Steps and Rationale

This document explains how the recordings in `data/combined/` become posture models, why each step works the way it does, and what the results do and don't show.

The results are a baseline: a starting point to improve on, not a finished detector.

## Summary

- The dataset is 192 recordings: 13 people, one session each, 15 postures, with three sensors (upper-back IMU, lower-back IMU, AirPods).
- Two recording setups are mixed. P01–P06 were recorded over USB at a steady 50 Hz. P07–P13 were recorded over Bluetooth, which loses about 40% of brace samples, so features are computed over time windows rather than fixed sample counts.
- **The AirPods make tech neck detectable.** Without calibration, tech neck recall rises from 41% with the back sensors alone to 70% with the AirPods added. Tech neck is back in scope as its own task.
- Seven model types were compared on people they hadn't seen. Random forest and gradient boosting lead on most tasks; random forest stays the reference model.
- Calibration helps, but its upright scores are inflated (see Step 3). The uncalibrated numbers are the fair reference: 0.69 on 3 seated postures and 0.62 on 4 with tech neck (random forest).
- Forward lean vs slouch is still the main confusion among the back postures: about 15% of each is read as the other, even with calibration.

## How to run it

From the repo root:

```bash
python -m pip install -r requirements.txt
python analysis/01_data_inspection.py      # optional: checks every recording
python analysis/02_preprocessing_data.py   # cleans and stacks the recordings
python analysis/04_extract_features.py     # builds 2-second feature windows
python analysis/05_baseline_model.py       # trains and compares all models (about 40 minutes)
```

All scripts read `data/combined/` by default. `--source brace_only` on 01–03 reruns the older brace-only recordings (see [Previous baseline](#previous-baseline-brace-only-3-people)).

`analysis/03_eda.py` is separate. It plots one participant's recordings straight from the files, so this pipeline doesn't affect it.

| Output | Location |
|---|---|
| Quality reports, stacked data, features, baselines | `data/processed/` |
| Metrics, tech neck check and figures | `results/` |

## The data

| | P01–P06 | P07–P13 |
|---|---|---|
| Brace connection | USB serial | Bluetooth, through a phone app |
| AirPods source | Sensor Logger over Wi-Fi | The same phone app |
| Brace samples per 60 s | about 3,090 (50 Hz, no gaps) | about 1,880 (intervals of 20, 40, 60 ms and longer) |
| Converted by | `sync_sensors.py` while recording | `standardize_data_files.py`, from `data/P07_Data` … `P13_data` |

Every recording pairs each brace sample with the nearest AirPods sample, never more than 15 ms apart (median 3–7 ms).

Three recordings are missing: P10 `seated_slouch`, P11 `seated_lean_right` and P12 `standing_tech_neck`.

**Columns used.** The two setups don't record the same AirPods fields, so the analysis uses only what both have ([data_sources.py](../analysis/data_sources.py)):

| Sensor | Channels |
|---|---|
| Upper and lower brace IMU | Accelerometer x, y, z (g) and gyroscope x, y, z (deg/s), for each sensor |
| AirPods | Pitch and roll (rad), rotation rate x, y, z (rad/s), user acceleration x, y, z, gravity x, y, z (m/s²) |

AirPods yaw and the quaternion are left out. Yaw is measured from wherever the head pointed when recording started, so it means something different in every recording, and the quaternion is blank for P07–P13.

## Step 1: Build feature windows by time

**File:** [04_extract_features.py](../analysis/04_extract_features.py)

**What it does:** it cuts each recording into 2-second windows by time, starting at its first sample. It then computes the mean and standard deviation of all 23 sensor channels, giving 46 features per window. A window is kept only if it has at least 50 samples and no gap longer than 250 ms. That gives 5,767 windows; 17 were dropped.

| Choice | Why |
|---|---|
| Windows by time, not by sample count | Bluetooth recordings have gaps. The earlier rule needed 100 consecutive 20 ms samples, and no Bluetooth recording has those, so P07–P13 produced no windows at all. |
| No interpolation across gaps | Filling gaps would smooth the Bluetooth recordings and shrink their standard deviation compared with the USB ones. Randomly thinning USB windows to Bluetooth density changes their standard deviation by less than 2%, so the received samples are enough. |
| At least 50 samples, no gap over 250 ms | Makes sure a window really covers its 2 seconds. Bluetooth windows average about 64 samples, USB windows 100. |
| 2-second windows, no overlap | Long enough to smooth out small movements, short enough to feel responsive live. Overlapping windows would share samples and make the dataset look bigger than it is. |
| Mean and standard deviation | The mean shows how each sensor is tilted relative to gravity, the main signal for a held posture. The standard deviation shows how much the person is moving. Both are cheap to compute live. |

| Participants | Windows each | Samples per window (median) |
|---|---|---|
| P01–P06 | 456–478 | 100 |
| P07–P13 | 399–435 | 63–66 |

## Step 2: Choose the tasks

**File:** [05_baseline_model.py](../analysis/05_baseline_model.py)

| Task | Classes |
|---|---|
| Upright vs slouch | Seated upright, seated slouch |
| Seated 3 postures | Upright, slouch, forward lean |
| Seated 4 with tech neck | The 3 above plus seated tech neck. New with the AirPods. |
| Seated 7 postures | Upright, slouch, forward lean, reclined, lean left, lean right, twist |
| Activity | Seated (seated postures and neck movements), standing, moving (sit to stand) |
| All 13 labels | The 7 seated postures, standing upright and slouch, sit to stand, and the 3 neck movements |

Tech neck is only in the 4-posture task. The other tasks keep their definitions from before the AirPods were added, so the results stay comparable. `results/tech_neck_behavior.csv` still records what the 3-posture model calls tech neck, which is what a live system would say if tech neck weren't a class.

The old protocol's walking and lifting tasks were replaced by the three neck movements.

## Step 3: Calibrate to each person

**File:** [04_extract_features.py](../analysis/04_extract_features.py) and [05_baseline_model.py](../analysis/05_baseline_model.py)

**What it does:** results are reported with and without calibration. Calibration subtracts the average of the first 10 seconds of the session's `seated_upright` recording from every mean feature. The windows covering those 10 seconds (65 in total) are removed before testing, under both settings, so both settings score exactly the same windows.

**Why:** sensors sit differently on each person, and calibration removes that offset. A live system can do the same by asking the wearer to sit upright for a few seconds at startup.

**Why not another recording as the baseline:** every participant now has one session, so the earlier design (baseline from the person's other session) isn't possible. `neck_side_to_side` is done sitting upright and was tested as a baseline instead. For 3 of 13 people, its back readings were closer to 5–7 other seated postures than to their own upright, so it isn't reliable.

**Why calibrated upright scores are inflated:** the upright test windows come from the same continuous hold as the baseline, so after calibration they sit almost exactly at zero. Random forest gets upright right 100% of the time with calibration, against 74% without. The calibrated upright-vs-slouch scores mostly measure this effect.

**Calibration still helps where upright isn't involved.** Slouch vs forward lean, which has no upright class, goes from 0.73 to 0.81 with calibration (random forest, all features, one seed). So part of the gain is real; how much a live system would see needs testing on calibrations made at a separate moment.

## Step 4: Compare models on people they haven't seen

**File:** [05_baseline_model.py](../analysis/05_baseline_model.py)

**What it does:** each model trains on 12 people and is tested on the 13th, rotating through all 13. The script stops with an error if a person ever appears in both training and testing.

| Choice | Why |
|---|---|
| Hold out a whole person | A live system has to work on someone new. A random split puts nearly identical neighboring windows from one recording in both sets, which would inflate the score. |
| Same features and test for every model | Differences in the results come from the model, not the setup. |
| Default settings, no tuning | There's no separate data for tuning, so tuning on these results would overstate them. |
| Scaling fitted on the training people only | Keeps information from the held-out person out of training. |
| 5 seeds for models with randomness | Stops one lucky run from deciding a result. The other models give the same result every run, so they use one. |
| Macro F1 alongside accuracy | Gives every class equal weight, so a model can't score well by ignoring a rare class. |
| Fixed reference model for confusion matrices | Random forest was the baseline before the comparison, so the figures don't depend on which model happened to win. |

**Models compared:**

| Model | Settings | How it works |
|---|---|---|
| Random forest | 200 trees, balanced class weights | Many decision trees vote |
| Gradient boosting | scikit-learn `HistGradientBoostingClassifier`, balanced class weights | Trees built in sequence, each correcting the last |
| Neural network | One hidden layer of 64 units | Learns nonlinear combinations of the features |
| Logistic regression | Balanced class weights | Weighted sum of the features |
| Linear discriminant analysis | Defaults | Models each class as a bell-shaped cluster |
| SVM (RBF kernel) | Balanced class weights | Finds a flexible boundary between classes |
| Nearest neighbors | 5 neighbors | Copies the label of the most similar training windows |

## Results

All numbers are accuracy on held-out people, averaged across the 13 people. **Bold** marks the highest score in each column.

### No calibration (the fair reference)

| Model | Upright vs slouch | Seated 3 postures | Seated 4 with tech neck | Seated 7 postures | Activity | All 13 labels |
|---|---|---|---|---|---|---|
| Random forest | 0.64 | 0.69 | 0.62 | 0.77 | 0.88 | **0.74** |
| Gradient boosting | 0.61 | 0.71 | **0.62** | 0.75 | **0.89** | 0.72 |
| Neural network | 0.67 | 0.71 | 0.57 | 0.79 | 0.87 | 0.68 |
| Logistic regression | 0.65 | 0.66 | 0.57 | **0.80** | 0.83 | 0.69 |
| Linear discriminant analysis | **0.67** | 0.66 | 0.52 | 0.76 | 0.85 | 0.70 |
| SVM (RBF kernel) | 0.66 | **0.72** | 0.60 | 0.79 | 0.84 | 0.69 |
| Nearest neighbors | 0.63 | 0.62 | 0.51 | 0.71 | 0.83 | 0.65 |

### Calibrated (upright scores inflated, see Step 3)

| Model | Upright vs slouch | Seated 3 postures | Seated 4 with tech neck | Seated 7 postures | Activity | All 13 labels |
|---|---|---|---|---|---|---|
| Random forest | 0.90 | **0.87** | 0.75 | **0.90** | 0.90 | **0.82** |
| Gradient boosting | **0.95** | 0.85 | **0.77** | 0.87 | **0.91** | 0.80 |
| Neural network | 0.90 | 0.74 | 0.70 | 0.84 | 0.89 | 0.79 |
| Logistic regression | 0.90 | 0.79 | 0.72 | 0.85 | 0.78 | 0.77 |
| Linear discriminant analysis | 0.83 | 0.77 | 0.66 | 0.80 | 0.85 | 0.77 |
| SVM (RBF kernel) | 0.88 | 0.78 | 0.72 | 0.86 | 0.84 | 0.79 |
| Nearest neighbors | 0.90 | 0.77 | 0.66 | 0.81 | 0.89 | 0.78 |

### Always guessing the most common class

| Upright vs slouch | Seated 3 postures | Seated 4 with tech neck | Seated 7 postures | Activity | All 13 labels |
|---|---|---|---|---|---|
| 0.50 | 0.32 | 0.27 | 0.15 | 0.75 | 0.09 |

Full numbers, including macro F1 and worst and best person, are in [baseline_metrics.csv](../results/baseline_metrics.csv). The per-person and per-seed breakdown is in [baseline_fold_metrics.csv](../results/baseline_fold_metrics.csv).

![Accuracy of every model on every task](../results/model_comparison.png)

Confusion matrices for random forest, calibrated:

![Seated 3 postures confusion matrix](../results/confusion_seated_3_postures.png)

![Seated 4 with tech neck confusion matrix](../results/confusion_seated_4_with_tech_neck.png)

![Upright vs slouch confusion matrix](../results/confusion_upright_vs_slouch.png)

## What the results show

### The AirPods make tech neck detectable

A side check with random forest (one seed) compared feature sets on the 4-posture task. The tech neck recall numbers are uncalibrated, so the upright inflation doesn't affect them.

| Features | Accuracy, no calibration | Tech neck recall, no calibration | Accuracy, calibrated |
|---|---|---|---|
| Back sensors only | 0.57 | 41% | 0.66 |
| AirPods only | 0.37 | 64% | 0.52 |
| Back sensors and AirPods | 0.60 | 70% | 0.75 |

The AirPods on their own can't tell the back postures apart (0.34 on 3 seated postures without calibration), but they add the head signal the back sensors lack. With both, tech neck is found 70% of the time; its main confusion is with upright (14%, calibrated).

Without tech neck as a class, the 3-posture model's answer for tech neck depends on the person: mostly slouch for 6 of 13 people, upright for 4 and forward lean for 3 (`results/tech_neck_behavior.csv`). So a class of its own is the way to warn people.

### Other findings

- **Random forest and gradient boosting are the strongest overall.** Between them they lead 3 of 6 uncalibrated columns and all 6 calibrated ones. Linear models do about as well on 7 seated postures without calibration (0.80 for logistic regression vs 0.77). Random forest stays the reference model.
- **Forward lean vs slouch is the main confusion among back postures.** In the calibrated 3-posture task, random forest gets forward lean right 85% of the time and slouch 76%. 15% of forward lean is read as slouch and 16% of slouch as forward lean.
- **Activity detection works without calibration** (0.88 for random forest). Calibration adds little (0.90), and for logistic regression it hurts (0.83 to 0.78).
- **A few people are consistently hard.** P01 is the worst or close to it on every seated task (0.28 on 3 postures without calibration, 0.64 with). P10's 0.00 on upright vs slouch without calibration is because P10 has no slouch recording: the test only holds upright windows, and all of them were read as slouch.
- **The Bluetooth participants score higher than the USB ones,** for example 0.77 vs 0.60 on 3 seated postures without calibration (random forest). The setups differ in participants, recorders and recording dates as well as hardware, so the cause can't be separated. It doesn't look like the sample gaps hurt the Bluetooth data.

## How far to trust the results

- **Calibrated upright scores are inflated** by the baseline coming from the same hold (Step 3). Compare models and feature sets on the uncalibrated numbers, or on tasks without upright.
- **Picking the top score is optimistic.** The same test both ranks the models and reports their scores, so the winner's score is likely a little high.
- **The models are untuned.** Tuning might change the order, especially for the neural network and SVM.
- **Small gaps mean little.** Each person has one recording per posture, so one misread recording moves that person's score a lot. Many differences between models are within the spread between people (see worst and best person in `baseline_metrics.csv`).

## Limitations

- **13 people, one session each.** A person's postures were all recorded in one wearing, so the tests don't cover a brace that has shifted or been put back on.
- **There are fewer independent samples than it looks.** Windows from one recording are very similar, so each task rests on one recording per person per posture.
- **Two recording setups.** They differ in sampling, AirPods source, participants and recorders. The models are trained on both, but a live system will use one.
- **Lab-style data:** each recording holds one posture. Real sitting involves drift and transitions that haven't been tested.
- **Nothing has run live yet.** All results come from recorded files.

## Next steps

1. Test calibration as a live system would use it: a baseline recorded at a separate moment from the upright test data, for example a short upright hold at the start of the session.
2. Add features that compare the two back sensors, such as their tilt difference, aimed at separating forward lean from slouch.
3. Look at P01's recordings to find out why that person is so hard to classify.
4. Build a replay script that feeds a recorded CSV through the same steps a live system would use: read samples, window them by time, then predict.
5. Combine the pieces for live use: check activity without calibration, calibrate at startup, then classify posture, including tech neck.

## Previous baseline (brace only, 3 people)

Before the AirPods, the pipeline ran on 88 brace-only recordings from 3 people with two sessions each (`data/raw_imu_brace_only/`). Its main results with random forest were 0.91 on calibrated upright vs slouch and 0.80 on calibrated 3 seated postures. Tech neck was dropped, because with only back sensors it was identified about 0% of the time.

That version also corrected a likely 180° flip of the upper sensor in 13 recordings from P01 session 2 (3-Nov). The correction still applies when running with `--source brace_only`, and is described in [02_preprocessing_data.py](../analysis/02_preprocessing_data.py).

Those results aren't directly comparable with the ones above: they used a different protocol (walking and lifting instead of neck movements), different people, no AirPods, and calibration from the other session.
