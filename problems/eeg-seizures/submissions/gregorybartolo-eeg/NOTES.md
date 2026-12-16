# Notes

What this does: three models, rank-averaged, then centred on each person.
1. Gradient-boosted trees (3 seeds) and 2. extra trees on hand-made features. Per channel: power in 10 bands
   (absolute and relative to the total), line length, amplitude, Hjorth mobility and complexity, skewness,
   kurtosis, zero crossings, nonlinear energy, spectral entropy, peak frequency and its share, spectral centroid,
   rhythmicity (autocorrelation peak at 0.1-1 s), steadiness of line length over 2-second pieces, max amplitude;
   plus channel synchrony (mean |correlation|, eigenvalues of the correlation matrix). Each feature is
   robust-scaled on the person's own windows (median, IQR), then pooled over channels (mean, std, max, mean of
   top 3, min, median), with left-right asymmetry, and the per-channel values kept too (944 columns).
3. A small 1D CNN shared by all 18 channels (input scaled by the person's median channel amplitude, 64 Hz),
   channel embeddings pooled by mean, max and std; augmentations: sign flip, left-right montage swap, circular
   time shift, gain. 14 epochs, about 8 minutes on 4 CPUs.
Last step: subtract each test person's median score, so a window is judged against that child's usual EEG
(no labels used, only the person's own windows).

What I tried (6-fold cross-validation by person on the 17 training people, AUROC over all windows):
- Baseline: 0.904.
- Rich features + gradient-boosted trees: 0.935 (0.939 with the per-person centring).
- Extra trees on the same features: 0.935; boosted + extra trees, rank average, centred: 0.9505.
- CNN alone: 0.935 (wider version, 128 Hz, 2 seeds: same, but 4x slower).
- All three, centred: 0.954 (with the wide CNN 0.955).

What did not work, and why:
- Logistic regression on the features: 0.854, it pulls the blend down.
- Shallower trees (depth 3, or 7 leaves): 0.913-0.926, worse.
- Per-person centring hurts the CNN alone (0.935 -> 0.909) but helps every blend.
- Hard people stay hard: chb06, chb13, chb14 (AUROC 0.6-0.8 within the person). Their seizures are short or
  look like their background.

Ideas left for the next person:
- Neighbouring windows are not usable as context here (negatives are sampled at random), so the gain must come
  from the 10 s itself: try 2-4 s sub-windows scored by the CNN and max-pooled.
- Self-supervised pretraining of the CNN on the unlabeled test-person windows (allowed: no labels).
- LightGBM with feature selection; a longer CNN schedule if the time budget allows.
