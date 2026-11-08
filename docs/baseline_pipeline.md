# Baseline Pipeline: Steps and Rationale

This document explains how the raw recordings become a first posture model, why each step works the way it does, and what the results do and don't show.

The results are a baseline: a starting point to improve on, not a finished detector.

## Summary

- The dataset is 88 of 90 planned recordings: 3 people, 15 posture labels, about 97 minutes at 50 Hz.
- 13 recordings had a flipped upper sensor, which is now corrected in preprocessing.
- On people the model hasn't seen, upright vs slouch reaches about 0.91 accuracy with calibration.
- Tech neck is the main unsolved posture: the 4-posture model almost never identifies it correctly.

## How to run it

From the repo root:

```bash
python -m pip install -r requirements.txt
python analysis/01_data_inspection.py      # optional: checks the raw files
python analysis/02_preprocessing_data.py   # applies the flip fix, merges recordings
python analysis/04_extract_features.py     # builds 2-second feature windows
python analysis/05_baseline_model.py       # trains, evaluates, saves results (about 1 minute)
```

`analysis/03_eda.py` is separate. It plots P01 session 1 straight from the raw files, so this pipeline doesn't affect it.

| Output | Location | In git? |
|---|---|---|
| Quality reports, merged data, features, baselines | `data/processed/` | Only `recording_quality_summary.csv`; the rest regenerate when you run the scripts |
| Metrics and confusion matrices | `results/` | Yes |

`.gitignore` covers `data/`, so any new recording must be added with `git add -f`, or it will be silently left out.

## Step 1: Correct the flipped upper sensor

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

**Still unconfirmed:** the rotation is inferred from the data. Nobody has yet confirmed the mounting with the person who recorded the session.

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

## Step 4: Calibrate to each person

**File:** [05_baseline_model.py](../analysis/05_baseline_model.py)

**What it does:** results are reported both with and without calibration. Calibration subtracts the average of the first 10 seconds of a person's `seated_upright` recording from their mean features.

**Why:** sensors sit differently on each person. Even when upright, the average `ay_lower` reading is about 0.35 for P01 and 0.0–0.15 for the others. A live system can handle this by asking the user to sit upright for a few seconds at startup.

**Why the baseline comes from the person's other session:** an earlier trial took the baseline from the same recording being tested, and upright vs slouch scored a perfect 1.00. That score was inflated, because the upright test data was being compared with itself. Using the other session removes this leak.

This is stricter than live use, where calibration and prediction would happen during the same wearing, so a live system may do better. That hasn't been tested yet.

## Step 5: Test on people the model hasn't seen

**File:** [05_baseline_model.py](../analysis/05_baseline_model.py)

**What it does:** it trains a random forest on two people and tests on the third, rotating through all three and repeating with 5 random seeds. The script stops with an error if a person ever appears in both training and testing.

| Choice | Why |
|---|---|
| Hold out a whole person | A live system has to work on someone new. A random split puts nearly identical neighboring windows from one recording in both sets, which would inflate the score. |
| Random forest | Works well on small tabular datasets, needs little tuning, and is fast enough for live use. |
| Macro F1 alongside accuracy | Gives every class equal weight, so a model can't score well by ignoring a rare class. |
| Majority-class accuracy | Shows what always guessing the most common class would score. |

**Tasks tested:** the five tasks range from a simple two-way choice up to all 15 labels, so the results show which goals are realistic now.

## Results

All numbers are accuracy on held-out people, averaged across the three people. "Calibrated" uses the method in Step 4.

| Task | No calibration | Calibrated | Calibrated, worst to best person | Always guessing |
|---|---|---|---|---|
| Seated upright vs slouch | 0.82 | **0.91** | 0.75–1.00 | 0.44 |
| Seated 4 postures | 0.46 | 0.51 | 0.34–0.65 | 0.26 |
| Seated 8 postures | 0.58 | 0.63 | 0.52–0.75 | 0.13 |
| Seated, standing or moving | **0.90** | 0.80 | 0.80–0.80 | 0.49 |
| All 15 labels | 0.56 | 0.56 | 0.47–0.66 | 0.09 |

Full numbers are in [baseline_metrics.csv](../results/baseline_metrics.csv), with the per-person breakdown in [baseline_fold_metrics.csv](../results/baseline_fold_metrics.csv).

![Upright vs slouch confusion matrix](../results/confusion_upright_vs_slouch.png)

![Seated 4 postures confusion matrix](../results/confusion_seated_4_postures.png)

## What the results show

- **Upright vs slouch is the best first live target.** Calibration raises it from 0.82 to 0.91.
- **Nearly all of its errors come from one recording.** Every window of `P03_s1_seated_slouch` is read as upright, which accounts for P03's 0.75. This recording has a weaker upper-sensor tilt than most other slouches, and it's worth finding out why.
- **Tech neck is the biggest gap.** In the 4-posture task, it's predicted correctly about 0% of the time and read as upright 60% of the time. Meanwhile, 30% of upright windows are read as tech neck. Averaged per person, the calibrated upper-sensor `az` reading differs from upright by only about 0.15–0.33 g, so the signal is small.
- **Forward lean and slouch still overlap.** 35% of forward lean windows are read as slouch, and 19% of slouch windows are read as forward lean.
- **Activity detection should skip calibration.** It scores 0.90 without calibration and 0.80 with it, probably because subtracting a seated baseline removes the absolute tilt that separates sitting from standing.

## Limitations

- **Three people is too few** to claim the model works for people in general. Each test also trains on only two people.
- **There are fewer independent samples than it looks.** Windows from one recording are very similar, so upright vs slouch really rests on 11 recordings, not 330 windows. One recording moved P03's score by 25 points.
- **Two recordings are missing:** `P01_s1_standing_tech_neck` and `P02_s1_seated_slouch`. The plan logs them as recorded, but they were never committed, and P02 has only one slouch recording as a result.
- **Lab-style data:** each recording holds one posture. Real sitting involves drift and transitions that haven't been tested.
- **Nothing has run live yet.** All results come from recorded files.

## Next steps

1. Add features that compare the two sensors, such as their tilt difference, aimed at tech neck and forward lean.
2. Build a replay script that feeds a recorded CSV through the same steps a live system would use: read samples, window them, then predict.
3. Combine the pieces for live use: check activity without calibration, calibrate at startup, then classify posture.
4. When recording is possible again, add more people. Also record calibration and posture in the same wearing to test the live setup properly.
5. Confirm the 3-Nov sensor mounting, and recover the two missing recordings if they turn up.
