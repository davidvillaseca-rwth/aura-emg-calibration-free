# Aura EMG data analysis

The scripts are `analysis/a1_sessions.py` to `a5_errors.py`, plus `pipeline/groups.py`; run them from the repo root. Unless I say
otherwise, scores are macro F1 on test-like windows with whole sessions held out.

## 1. Most of the signal is noise

Holding a gesture raises EMG amplitude by only 0.4 to 0.9 dB over rest (median per channel). Clean
surface EMG for a fist would usually rise 10 to 20 dB. Fist and open peak at about +3.5 dB, while
pinch, point and thumb-up stay within ±0.7 dB of rest (`fig_dynamics.png`).

The same person's data is hard to classify too. Trained on that person's own labels, a linear model
averages 0.78, and the worst session gets 0.42. The cross-person pipeline was already at 0.76 when I
measured this, so there isn't much headroom.

Pinch is the hardest class, at F1 0.52. Of 170 pinch windows, 73 were predicted as rest. Point and
thumb-up are the next most confused pair.

## 2. Where the information is

Gesture information increases with frequency. The 75 to 125 Hz band is about 1.6 times as informative
as 20 to 45 Hz (`fig_spectral_fisher.png`). At 250 Hz sampling the recording stops at 125 Hz, so the
most useful band sits right at the edge of what the device captures.

The model mostly uses how the channels move together. Per-person aligned covariance (Riemannian)
features account for about 44% of LightGBM's gain and channel correlations for about 18%; plain
amplitude contributes little. No channel is consistently the best one. The most informative channel
changes from session to session, which suggests the electrodes sit differently on each person.

The IMU accounts for about 16% of the gain. The single most used feature is the accelerometer's fine
jitter (`imu_dif_az`): holding a contraction shakes the device about 2 to 3 times more than resting
does, and moving into the gesture gives a large spike around 0.5 s. The IMU mostly tells rest from
gesture and says little about which gesture it is.

## 3. Timing

Activation peaks 0.5 to 1.5 s after the cue and then fades, because people relax during the 3 s hold.
The test windows are centered in the gesture (the predicted offset is about 0.8 s), so they start just
after the peak. The channel pattern is most stable between 1.4 and 2.1 s.

Amplitude also drifts over a session, dropping about 3 dB from the first block (fist) to the last
(thumb-up). From rest windows alone, a model can tell which block they came from 39% of the time,
where chance is 20%. Since the gestures are always recorded in the same order, some of this drift is
tangled up with the class.

## 4. Recording problems

| Issue | Evidence | Fix | Effect |
|---|---|---|---|
| The `t` column's clock is wrong | Mains peaks land exactly on 50/60 Hz only at 250 Hz | Treat the data as fixed 250 Hz, no resampling | Part of the +0.02 from v4 to v5 |
| Mains hum | 50 Hz in 20 sessions, 60 Hz in 7 | Notch filters at 50, 60 and 100 Hz | In v5 |
| 120 Hz harmonic in every 60 Hz file | Clear spectral peak | Tried a 120 Hz notch and a 115 Hz low-pass | No gain, not used |
| Broken channel | train_5 ch8 is 36 times noisier than normal | Zeroed | In v5 |
| Possibly wrong labels | The camera disagrees with the instructed gesture in about 30% of gesture segments, and model accuracy there is 0.65 vs 0.71 | Tried down-weighting those segments | No gain, not used |

## 5. Two recording groups

The sessions with 60 Hz mains (train_10, 11, 15, 16, 22, 23 and 24, plus test_3 and test_5) behave like
a different setup, probably a different site:

- they score 0.53 to 0.58 F1, against 0.81 for the 50 Hz sessions
- their median frequency is higher (61 vs 44 Hz)
- they carry less gesture information at every frequency
- the camera agrees with the instructed gesture less often (0.49 vs 0.77)

This matters for the leaderboard because test_3 and test_5 hold 170 of the 348 test actions (49%), and
the model over-predicts rest on both.

Training each group only on its own sessions (`GROUP_W=0` in `final.py`) helped the 60 Hz group:

| | 50 Hz group | 60 Hz group | Overall |
|---|---|---|---|
| v5, no grouping | 0.812 | 0.534 | 0.7534 |
| Same-group sessions weighted ×3 | 0.807 | 0.559 | 0.7546 |
| Same group only (v7) | 0.804 | 0.585 | 0.7589 |

## 6. Test set vs training set

A classifier can tell training windows from test windows (after per-file normalization) with AUC 0.72,
a moderate shift. The features driving it are median frequency and the spatial pattern, which is the
60 Hz effect again: the test set is about 49% 60 Hz, against 25% of the training sessions.

The model is over-confident. Predictions with confidence of 0.77 or less are right only 60% of the
time.

## 7. Ideas for the network, and what happened

These were the design ideas I took from the analysis. The result of each is in parentheses.

1. Keep full time resolution in the first layers, because the useful information is at 75 to 125 Hz.
   Use short kernels and only downsample after the channels have been mixed. (Built into CovNet.)
2. Build the network around covariance, since the spatial-covariance pattern is the strongest signal:
   learned spatial filters, band-pass, log-variance, or a covariance head on top of convolutions.
   (CovNet: the best single model, 0.700 vs 0.659 for the deep CNN.)
3. Adapt to each person at prediction time with adaptive BatchNorm, recomputing BN statistics on each
   test file. (Hurt, -0.016. Euclidean alignment already does this job.)
4. Model the recording group with group-specific BatchNorm or fine-tuning. (Fine-tuning helped the
   networks on their own; in the full pipeline the gain was +0.003.)
5. Use the camera's 8 finger-curl values as a second training target. This should help pinch most,
   since the camera's pinch value separates pinch from rest (0.59 vs 0.17). (Helped, +0.018 for the
   CNN alone.)
6. Feed the IMU only its new samples (it runs at about 100 Hz with repeated rows) and use accelerometer
   differences for the tremor signal. (Not tried.)
7. Calibrate the confidences with temperature scaling or mixup, because pseudo-labeling depends on
   them. (Not tried.)
