# Notes

What this does: the network of gregorybartolo-resnet1d (small 1D ResNet, widths 32-64-96-128, on
random 2.5 s crops, test ECG scored by averaging 7 sliding windows), trained four times and
averaged: seed 0 kernel 7, seed 1 kernel 9, seed 2 kernel 7 with mixup (alpha 0.4), seed 3 kernel 7.
20 epochs each. The run times its first batches and trains as many of the four as fit in 34
minutes, so a slow machine gets fewer networks rather than a timeout. On a GitHub runner one
network takes about 7 minutes, so all four fit.

Local score (scorer metric, test fold, run once at the end): macro AUROC 0.9366, macro AUPRC 0.8415,
against 0.9344 / 0.8346 for gregorybartolo-resnet1d on the same machine. 2829 s for the four networks
on 4 threads of an Apple M-series CPU; a GitHub runner was about 1.5x faster on the single network.

Validation: PTB-XL fold 9 held out (patients separated, unlike a random split), trained on folds
1-8. Mean AUROC on fold 9:

| Model | Fold 9 |
|---|---|
| gregorybartolo-resnet1d (seed 0) | 0.9371 |
| same, seed 10 | 0.9346 |
| kernel 9, seed 1 | 0.9337 |
| mixup alpha 0.4 | 0.9340 |
| 2 blocks per stage (2x time) | 0.9355 |
| widths 64-128-192-256 (4x time) | 0.9348 |
| 5 s crops instead of 2.5 s (2x time) | 0.9334 |
| 40 epochs instead of 20 | 0.9320 |
| EMA of the weights (decay 0.999) | 0.923-0.929, worse |
| Any ensemble of 4 of the above | 0.9376-0.9382 |

Seed to seed, one network moves by about 0.003, so most single changes above are noise. Averaging
four networks is the one change that is reliably above a single one (about +0.003 over the mean
single network).

Also tried, no gain: test windows every 0.5 s or 0.25 s instead of 1.25 s, averaging logits or
taking the max instead of averaging probabilities (max is worse); blending with the
gradient-boosted trees of the baseline (on a random holdout).

Ideas left for the next person:
- More resolution: the 500 Hz version of PTB-XL (prepare.py keeps 100 Hz).
- Inception1d (kernels 39/19/9) is about 3x slower than this net on CPU; with smaller kernels it
  might fit and add diversity to the ensemble.
- Pretraining on other public 12-lead ECG sets (Chapman-Shaoxing, Georgia) before PTB-XL.
