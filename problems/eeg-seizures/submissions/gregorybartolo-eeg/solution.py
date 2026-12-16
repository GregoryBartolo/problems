"""Baseline: for each channel, the power in the classic EEG bands, line length (seizures make the trace
larger and busier) and variance, each compared with the person's own typical window, then a
gradient-boosted tree model."""
import numpy as np
from scipy.signal import welch
from sklearn.ensemble import HistGradientBoostingClassifier

BANDS = ((0.5, 4), (4, 8), (8, 13), (13, 30), (30, 60))


def window_features(X):
    rows = []
    for start in range(0, len(X), 500):
        chunk = X[start:start + 500]
        freq, power = welch(chunk, fs=128, nperseg=256, axis=1)  # windows x freqs x channels
        f = [np.log(power[:, (freq >= lo) & (freq < hi)].sum(1) + 1e-6) for lo, hi in BANDS]
        f += [np.log(np.abs(np.diff(chunk, axis=1)).mean(1) + 1e-6), np.log(chunk.std(1) + 1e-6)]
        rows.append(np.concatenate(f, axis=1))
    return np.vstack(rows).astype(np.float32)


def features(X, groups):
    F = window_features(X)
    rel = np.empty_like(F)
    for g in np.unique(groups):
        idx = groups == g
        rel[idx] = F[idx] - np.median(F[idx], axis=0)
    return np.hstack([F, rel, rel.mean(1, keepdims=True), rel.max(1, keepdims=True)])


def predict(X_train, y_train, X_test, channels, groups_train, groups_test):
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=0)
    model.fit(features(X_train, groups_train), y_train)
    return model.predict_proba(features(X_test, groups_test))[:, 1]
