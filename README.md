# Aura calibration-free EMG challenge

My solution for the PiEEG "Aura: Calibration-Free EMG Challenge" on Kaggle. The task is to classify
six hand gestures (`rest, fist, open, pinch, point, thumb-up`) from 1.4 s windows of 8-channel forearm
EMG plus IMU, recorded with the Aura band, for people who are not in the training data.

| | Validation (macro F1)¹ | Public leaderboard |
|---|---|---|
| Final submission (v11) | 0.784 | 0.870 |
| First baseline (v1) | 0.657 | 0.585 |

¹ Scored on test-like windows with whole sessions held out (`GroupKFold(7)` by session). The public
leaderboard covers only about 34% of the test set (roughly 118 actions), so a single public score moves
by about ±0.04 from sampling alone. I used validation to make decisions.

## Quick start

```bash
pip install -r requirements.txt
# put vr-calibration-free-emg-challenge-pieeg.zip in this folder
python run_all.py            # -> submission_latest.csv (the v11 recipe), ~10 min on an RTX 3060
python run_all.py --cv       # + full session-held-out validation (~1 h)
python run_all.py --live     # + validate and train the live / on-device models (models/)
```

To check that this works, I copied only the scripts and the raw zip into an empty folder and ran
`run_all.py`. The result matched the uploaded v11 on 96.8% of test actions. The other 3% differ
because GPU training isn't deterministic, which is the same variation you get between random seeds.

## Repository layout

```
run_all.py        one command from the Kaggle zip to a submission
pipeline/         the reproducible pipeline (all scripts run from the repo root)
analysis/         data analysis scripts, REPORT.md and figures
experiments/      one-off probes and ablation scripts behind the decisions below
```

`data/`, `cache/`, `models/` and submission files are created locally and are not in the repo.

## Pipeline

All scripts are in `pipeline/`; `common.py` and `lgbm.py` hold the shared helpers.

1. `convert.py` converts the xlsx files to pickles in `cache/`.
2. `groups.py` tags each file by its mains hum. Seven training sessions, plus test_3 and test_5, were
   recorded with 60 Hz mains, and they behave like a different setup from the 50 Hz ones.
3. `features.py` cuts the training sessions into 1.4 s windows in the same format as the test set, and
   cleans the signal. It treats the data as a fixed 250 Hz stream, because the `t` column's clock is
   off (the mains peaks only land on exactly 50 or 60 Hz when you assume 250 Hz). It also applies
   50/60/100 Hz notch filters and zeroes one broken channel (train_5 ch8). It then computes about 350
   hand-built features per window, covering amplitude, spectrum, channel correlations, the shape over
   time, and the IMU.
4. `riemann.py` computes channel covariances per frequency band, re-centers them on each person's own
   average (Riemannian alignment), and maps them to tangent-space features.
5. `cnn.py prep` builds the network inputs: a 280-sample center crop at 250 Hz, with per-person channel
   scaling and Euclidean alignment (whitening).
6. `curls.py` pulls the camera's finger-curl readings for each training window. The networks learn to
   predict these as a second target.
7. `cnn.py` trains two networks on everyone and then fine-tunes each on its recording group. One is a
   deep 1-D CNN. The other, CovNet, passes the signal through a learnable band-pass filter bank at the
   full sample rate, mixes channels per band, and feeds the matrix log of the covariance to a small
   head. CovNet is the best single model. Both networks also predict the finger curls and average over
   small time shifts at prediction time.
8. `final.py` trains LightGBM only on sessions from the same recording group, blends it with the two
   networks (geometric mean with weights 0.40 / 0.25 / 0.35), runs two rounds of pseudo-labeling on
   each test file, and writes the argmax to `submission_latest.csv`.

## What helped

Validation score after each change, in the order I found them:

| Step | Validation |
|---|---|
| LightGBM on window features, normalized per session | 0.657 |
| Validate on windows centered in each gesture; per-file pseudo-labeling; blend with a CNN | 0.698 |
| Riemannian-aligned covariance features; Euclidean-aligned CNN | 0.733 |
| 3 CNN seeds, averaged over time shifts | 0.741 |
| Signal cleaning (true 250 Hz, mains notch, broken channel) | 0.7545 |
| LightGBM trained per recording group (50 vs 60 Hz) | 0.759 |
| Finger-curl auxiliary target for the CNN | 0.766 |
| CovNet | 0.780 |
| Group fine-tuning of the networks; CovNet without electrode-rotation augmentation | 0.784 |

Things I tried that didn't help: adaptive BatchNorm, a ShallowConvNet, per-class decision biases,
down-weighting segments where the camera disagreed with the label, a pinch-vs-rest specialist, a
120 Hz notch and low-pass, and a long list of CovNet variants (finer bands, split-window covariance,
IMU covariance, channel-mixing augmentation, more or fewer spatial filters, more dropout, more epochs).
`analysis/REPORT.md` has the data analysis behind these choices.

## Live mode (`pipeline/live.py`)

The leaderboard pipeline looks at a whole test file at once: it computes per-file statistics and
pseudo-labels the file. That isn't possible on the device, where a new person puts on the band and
makes one gesture at a time. In live mode the person relaxes for about 15 s first (around 10 rest
windows, no labels needed), and after that every 1.4 s window is classified on its own:

```python
import sys; sys.path.insert(0, "pipeline")
from live import LiveRecognizer
rec = LiveRecognizer("models").calibrate(rest_windows)   # raw DataFrames: t, ch1..ch8, ax..gz, imu_new
label, probs = rec.predict(window)
```

The warm-up gives the person's feature normalization, channel scale, alignment matrices and
Riemannian reference, and it detects 50 vs 60 Hz from the hum. The models are trained with the same
rest-only reference, so training and live use the same transforms. Here is how it scores with whole
sessions held out and a warm-up of k rest windows:

| Warm-up (rest windows) | Rest time | Live macro F1 | 50 Hz group | 60 Hz group |
|---|---|---|---|---|
| 5 | ~7 s | 0.673 | 0.712 | 0.532 |
| 10 (recommended) | ~14 s | 0.711 | 0.759 | 0.550 |
| 30 | ~45 s | 0.737 | 0.788 | 0.563 |
| Leaderboard mode, for comparison | | 0.784 | 0.821 | 0.638 |

Scores are on 1,355 test-like windows, not counting the warm-up windows. Live mode costs about 0.07
F1 with a 15 s warm-up, and a longer warm-up keeps helping. In validation the warm-up windows are the
session's first rest periods, which are spread over its first few minutes. One continuous 15 s rest on
the device will be less varied, so I'd expect results near the low end.

### Self-calibration

Since a longer warm-up helps, `predict()` keeps calibrating while the band is in use. Windows the
model calls rest with probability above 0.8 join the calibration set, and the per-user statistics are
recomputed every 10 windows. The models themselves are never retrained. I checked this with a causal
replay of each held-out session in time order (`pipeline/live_adapt.py`), using a 10-window warm-up
and the same trained models for every row:

| Calibration | Live macro F1 | 50 Hz group | 60 Hz group |
|---|---|---|---|
| Warm-up only | 0.709 | 0.756 | 0.551 |
| Self-calibration, threshold 0.6 | 0.727 | 0.771 | 0.576 |
| Self-calibration, threshold 0.8 (default) | 0.727 | 0.768 | 0.584 |
| Self-calibration, threshold 0.9 | 0.725 | 0.765 | 0.584 |
| Oracle (adds only the truly-rest windows) | 0.734 | 0.778 | 0.581 |

Self-calibration closes about three quarters of the gap to the oracle, and the result barely depends on
the threshold. Pass `adapt=False` to `predict()` to turn it off.

`python pipeline/live.py demo` replays a recorded session through `LiveRecognizer` to check that everything
runs end to end.

## Limitations

- Pinch is still the weakest class and is often mistaken for rest. It barely changes the forearm EMG
  (about 0 dB), so most of the information isn't in this signal.
- The 60 Hz sessions score around 0.63, against about 0.82 for the 50 Hz sessions.
- There are no participant IDs, so the same person may appear in several sessions. Validation could be
  optimistic because of that.
