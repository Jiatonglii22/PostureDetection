# Baseline Pipeline: Steps and Rationale

This document explains how the raw recordings become posture models, why each step works the way it does, and what the results do and don't show.

The results are a baseline: a starting point to improve on, not a finished detector.

## Summary

- The dataset is 88 of 90 planned recordings: 3 people, 15 recorded postures, about 97 minutes at 50 Hz.
- 13 recordings probably had a flipped upper sensor, which is corrected in preprocessing.
- Tech neck is out of scope, because the sensors sit on the back rather than the neck. That leaves 13 labels.
- Seven model types were compared on people they hadn't seen. Random forest is the most consistent, and it's the current reference model.
- Upright vs slouch reaches 0.91 accuracy with calibration. Forward lean is the main remaining problem: 35% of those windows are read as slouch.

## How to run it

From the repo root:

```bash
python -m pip install -r requirements.txt
python analysis/01_data_inspection.py      # optional: checks the raw files
python analysis/02_preprocessing_data.py   # applies the flip fix, merges recordings
python analysis/04_extract_features.py     # builds 2-second feature windows
python analysis/05_baseline_model.py       # trains and compares all models (about 5 minutes)
```

`analysis/03_eda.py` is separate. It plots P01 session 1 straight from the raw files, so this pipeline doesn't affect it.

| Output | Location | In git? |
|---|---|---|
| Quality reports, merged data, features, baselines | `data/processed/` | Only `recording_quality_summary.csv`; the rest regenerate when you run the scripts |
| Metrics, tech neck check and figures | `results/` | Yes |

`.gitignore` covers `data/`, so any new recording must be added with `git add -f`, or it will be silently left out.

## Step 1: Correct the likely flipped upper sensor

**File:** [02_preprocessing_data.py](../analysis/02_preprocessing_data.py)

**What it does:** for 13 P01 session 2 recordings dated 3-Nov, it multiplies `ay_upper`, `az_upper`, `gy_upper` and `gz_upper` by -1. Each recording's entry in `recording_quality_summary.csv` shows whether it was corrected.

**Why:** these recordings look like the upper sensor was remounted rotated 180° about its x axis when the session resumed. That rotation reverses the y and z axes and leaves x unchanged. Left alone, the model would learn the wrong signal for these postures.

**Evidence:**

| Check | Result |
|---|---|
| Accelerometer | The fix moves 12 of 13 recordings closer to the same posture in other sessions. The 13th, `standing_upright`, barely tilts, so it can't show the flip either way. |
| Control | Applying the same flip to the other 75 recordings makes only 5 of them closer. |
| Gyroscope | The `gy` correlation between upper and lower sensors is -0.93 to -0.99 for this session's lifts and sit-to-stand, versus +0.85 to +0.99 in the other sessions. |
| Lower sensor | Looks normal in these recordings, so only the upper sensor was affected. |
| P01 session 2 from 1-Nov | `seated_upright` and `seated_lean_right` look normal and aren't corrected. |

**Why in code, not by editing files:** the raw recordings stay as they were collected, and the correction stays visible and easy to undo.

**Still unconfirmed:** the team thinks the flip is likely but doesn't know for sure, because the rotation is inferred from the data. Removing the 13 recordings entirely barely changes random forest accuracy in a one-off check (for example, 0.81 instead of 0.80 on 3 seated postures), so the result doesn't depend on this correction.

## Step 2: Stop scripts overwriting each other

**File:** [01_data_inspection.py](../analysis/01_data_inspection.py)

**What it does:** script 01 now writes `raw_inspection_summary.csv`, while script 02 keeps writing `recording_quality_summary.csv`.

**Why:** both scripts wrote to the same filename with different columns, so whichever ran last replaced the other's report.

## Step 3: Build feature windows

**File:** [04_extract_features.py](../analysis/04_extract_features.py)

**What it does:** it cuts each recording into 2-second windows and computes the mean and standard deviation of all 12 sensor channels, giving 24 features per window and 2,910 windows in total. It stops with an error if any sample interval isn't exactly 20 ms.

| Choice | Why |
|---|---|
| 2-second windows | Long enough to smooth out small movements, and short enough to feel responsive in a live system. |
| No overlap | Overlapping windows share samples, which would make the dataset look bigger than it is. |
| Mean | Shows how each sensor is tilted relative to gravity, which is the main signal for a held posture. |
| Standard deviation | Shows how much the person is moving. |
| Simple features | Easy to compute live and to explain, so later improvements have a clear starting point. |

Tech neck windows are still built here, but no model task uses them for training or scoring.

## Step 4: Remove tech neck as a label

**File:** [05_baseline_model.py](../analysis/05_baseline_model.py)

**What it does:** `seated_tech_neck` and `standing_tech_neck` are left out of every task. The recordings stay in `data/raw_imu_brace_only/`, and `results/tech_neck_behavior.csv` records what the model does with tech neck windows.

**Why:** tech neck happens mainly at the neck, and the sensors sit on the upper and lower back. The team expected this limit when designing the study, and the data supports it. With tech neck as a class, random forest identified it correctly about 0% of the time, and 60% of those windows were read as upright. Averaged per person, the calibrated upper-sensor `az` reading differs from upright by only about 0.15–0.33 g.

**What this means for scores:** accuracy rises after removal, for example from 0.51 on 4 seated postures to 0.80 on 3. Much of that rise comes from removing a hard class, so it isn't evidence that the model improved.

**What this means for live use:** the live system will still see people in tech neck, and it has to give them one of its other labels. The 3-posture model usually calls it upright, and the outcome varies by person:

| Held-out person | Read as upright | Read as slouch |
|---|---|---|
| P01 | 12% | 88% |
| P02 | 79% | 21% |
| P03 | 100% | 0% |

So someone in tech neck can't be expected to get a warning. Detecting it would probably need a sensor nearer the neck.

## Step 5: Calibrate to each person

**File:** [05_baseline_model.py](../analysis/05_baseline_model.py)

**What it does:** results are reported both with and without calibration. Calibration subtracts the average of the first 10 seconds of a person's `seated_upright` recording from their mean features.

**Why:** sensors sit differently on each person. Even when upright, the average `ay_lower` reading is about 0.35 for P01 and 0.0–0.15 for the others. A live system can handle this by asking the user to sit upright for a few seconds at startup.

**Why the baseline comes from the person's other session:** an earlier trial took the baseline from the same recording being tested, and upright vs slouch scored a perfect 1.00. That score was inflated, because the upright test data was being compared with itself. Using the other session removes this leak.

This is stricter than live use, where calibration and prediction would happen during the same wearing, so a live system may do better. That hasn't been tested yet.

## Step 6: Compare models on people they haven't seen

**File:** [05_baseline_model.py](../analysis/05_baseline_model.py)

**What it does:** each model trains on two people and is tested on the third, rotating through all three. The script stops with an error if a person ever appears in both training and testing.

| Choice | Why |
|---|---|
| Hold out a whole person | A live system has to work on someone new. A random split puts nearly identical neighboring windows from one recording in both sets, which would inflate the score. |
| Same features and test for every model | Differences in the results come from the model, not the setup. |
| Default settings, no tuning | With 3 people there's no separate data for tuning, so tuning on these results would overstate them. |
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

All numbers are accuracy on held-out people, averaged across the three people. **Bold** marks the highest score in each column.

### Calibrated

| Model | Upright vs slouch | Seated 3 postures | Seated 7 postures | Seated, standing or moving | All 13 labels |
|---|---|---|---|---|---|
| Random forest | **0.91** | **0.80** | 0.77 | **0.82** | 0.64 |
| Gradient boosting | **0.91** | 0.73 | 0.71 | 0.80 | 0.58 |
| Neural network | 0.71 | 0.64 | **0.84** | 0.79 | 0.60 |
| Logistic regression | 0.72 | 0.73 | 0.81 | 0.80 | 0.62 |
| Linear discriminant analysis | 0.74 | 0.53 | 0.75 | 0.75 | 0.62 |
| SVM (RBF kernel) | 0.65 | 0.59 | 0.79 | 0.80 | 0.62 |
| Nearest neighbors | 0.62 | 0.55 | 0.77 | 0.81 | **0.68** |

### No calibration

| Model | Upright vs slouch | Seated 3 postures | Seated 7 postures | Seated, standing or moving | All 13 labels |
|---|---|---|---|---|---|
| Random forest | 0.82 | **0.72** | 0.75 | **0.89** | 0.69 |
| Gradient boosting | 0.74 | 0.68 | 0.74 | 0.88 | 0.65 |
| Neural network | 0.79 | 0.67 | 0.79 | 0.86 | 0.66 |
| Logistic regression | **0.84** | 0.64 | 0.78 | 0.85 | **0.70** |
| Linear discriminant analysis | 0.74 | 0.62 | **0.81** | 0.77 | 0.68 |
| SVM (RBF kernel) | 0.62 | 0.54 | 0.76 | 0.85 | 0.69 |
| Nearest neighbors | 0.72 | 0.64 | 0.77 | 0.83 | 0.69 |

### Always guessing the most common class

| Upright vs slouch | Seated 3 postures | Seated 7 postures | Seated, standing or moving | All 13 labels |
|---|---|---|---|---|
| 0.44 | 0.36 | 0.15 | 0.48 | 0.10 |

Full numbers, including macro F1 and worst and best person, are in [baseline_metrics.csv](../results/baseline_metrics.csv). The per-person and per-seed breakdown is in [baseline_fold_metrics.csv](../results/baseline_fold_metrics.csv).

![Accuracy of every model on every task](../results/model_comparison.png)

Confusion matrices for random forest, calibrated:

![Upright vs slouch confusion matrix](../results/confusion_upright_vs_slouch.png)

![Seated 3 postures confusion matrix](../results/confusion_seated_3_postures.png)

## What the results show

- **Random forest is the most consistent choice.** It's highest or tied on calibrated upright vs slouch, calibrated 3 seated postures, and uncalibrated activity, which are the setups a live system would rely on most. It isn't the best at everything: the neural network leads on 7 seated postures (0.84 vs 0.77).
- **Tree models benefit most from calibration on upright vs slouch.** Random forest goes from 0.82 to 0.91, and gradient boosting from 0.74 to 0.91. Logistic regression gets worse, from 0.84 to 0.72, and the neural network drops from 0.79 to 0.71. The cause hasn't been investigated.
- **Random forest's upright vs slouch errors nearly all come from one recording.** Every window of `P03_s1_seated_slouch` is read as upright, which accounts for P03's 0.75. This recording has the weakest upper-sensor tilt of the slouches, and it's worth finding out why.
- **Forward lean is the main remaining problem.** In the 3-posture task, random forest gets upright right 98% of the time and slouch 80%, but forward lean only 59%. 35% of forward lean windows are read as slouch, and 20% of slouch windows are read as forward lean.
- **Activity detection should skip calibration.** Most models drop with it (random forest goes from 0.89 to 0.82), while nearest neighbors and linear discriminant analysis change little. The drop is probably because subtracting a seated baseline removes the absolute tilt that separates sitting from standing. All 13 labels also score lower with calibration for every model except nearest neighbors, which barely changes.

## How far to trust the model ranking

- **Small gaps mean little.** Each person has few recordings, so one misread recording moves the 3-person average by about 8 points on upright vs slouch, about 6 on 3 postures, and about 2 on 7 postures. Many of the differences in the tables are within that range.
- **Picking the top score is optimistic.** The same test both ranks the models and reports their scores, so the winner's score is likely a little high. New participants would give a fairer test of the chosen model.
- **The models are untuned.** Tuning might change the order, especially for the neural network and SVM.
- **Only models on the 24 summary features were tried.** Models that learn directly from the raw signal, such as 1D CNNs, weren't tested. They usually need much more than 3 people's data.

## Limitations

- **Three people is too few** to claim the models work for people in general. Each test also trains on only two people.
- **There are fewer independent samples than it looks.** Windows from one recording are very similar, so upright vs slouch really rests on 11 recordings, not 330 windows.
- **Two recordings are missing:** `P02_s1_seated_slouch` matters most, because P02 has only one slouch recording as a result. `P01_s1_standing_tech_neck` is also missing, but it's now out of scope. The plan logs both as recorded, but they were never committed.
- **Tech neck can't be detected,** and people in that posture will usually be told they look upright.
- **Lab-style data:** each recording holds one posture. Real sitting involves drift and transitions that haven't been tested.
- **Nothing has run live yet.** All results come from recorded files.

## Next steps

1. Record more participants, with two sessions each, removing and refitting the sensors between sessions. This is the most valuable next step, and it also gives the chosen model a fairer test. Mark each sensor's orientation first, so a flip can't happen again.
2. Re-record `P02_s1_seated_slouch` with a fresh `seated_upright`. If P01 is available, re-record their session 2 as a new session, which would also settle the flip question. Session names beyond `s1` and `s2` need a small code change in the calibration step.
3. Add features that compare the two sensors, such as their tilt difference, aimed at separating forward lean from slouch.
4. Build a replay script that feeds a recorded CSV through the same steps a live system would use: read samples, window them, then predict.
5. Combine the pieces for live use: check activity without calibration, calibrate at startup, then classify posture.
