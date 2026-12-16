"""Three models, rank-averaged, then centred on each person.

1. Gradient-boosted trees and 2. extra trees on hand-made EEG features: per channel, the power in 10 bands
(absolute and relative), line length, Hjorth parameters, skewness, kurtosis, zero crossings, spectral
entropy and peak, rhythmicity (autocorrelation), steadiness over 2-second pieces, plus channel synchrony.
Every feature is robust-scaled on the person's own windows (median and IQR), then pooled over channels
(mean, std, max, top 3, min) so that the seizure's location matters less.
3. A small 1D CNN shared by all 18 channels (on person-scaled EEG at 64 Hz), pooled over channels.
Finally each person's median score is subtracted: a window is judged against the same child's usual EEG.
"""

import numpy as np
from scipy.signal import welch
from scipy.stats import skew, kurtosis
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
import torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(4)

FS = 128
BANDS = ((0.5, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 13), (13, 20), (20, 30), (30, 45), (45, 60))
PAIRS_LR = [(0, 12), (1, 13), (2, 14), (3, 15), (4, 8), (5, 9), (6, 10), (7, 11)]


def chunk_features(x):  # x: n x T x C
    n, T, C = x.shape
    freq, p = welch(x, fs=FS, nperseg=256, axis=1)  # n x F x C
    tot = p[:, (freq >= 0.5) & (freq < 60)].sum(1) + 1e-9
    bp = np.stack([p[:, (freq >= lo) & (freq < hi)].sum(1) for lo, hi in BANDS], 1)  # n x B x C
    f = [np.log(bp + 1e-9), np.log(bp / tot[:, None] + 1e-9)]
    pn = p[:, (freq >= 0.5) & (freq < 60)]
    pn = pn / pn.sum(1, keepdims=True)
    sel = freq[(freq >= 0.5) & (freq < 60)]
    ent = -(pn * np.log(pn + 1e-12)).sum(1)
    peak = sel[pn.argmax(1)]
    peakfrac = pn.max(1)
    cent = (pn * sel[None, :, None]).sum(1)
    d1 = np.diff(x, axis=1); d2 = np.diff(d1, axis=1)
    v0, v1, v2 = x.var(1) + 1e-9, d1.var(1) + 1e-9, d2.var(1) + 1e-9
    mob = np.sqrt(v1 / v0); comp = np.sqrt(v2 / v1) / mob
    ll = np.abs(d1).mean(1)
    xc = x - x.mean(1, keepdims=True)
    zc = (np.diff(np.sign(xc), axis=1) != 0).mean(1)
    ne = (x[:, 1:-1] ** 2 - x[:, :-2] * x[:, 2:]).mean(1)
    # 2-second sub-windows: how steady the activity is
    sub = x.reshape(n, 5, T // 5, C)
    sll = np.log(np.abs(np.diff(sub, axis=2)).mean(2) + 1e-6)  # n x 5 x C
    # autocorrelation rhythmicity: max autocorr at lags 0.1-1 s
    xf = np.fft.rfft(xc, n=2 * T, axis=1)
    ac = np.fft.irfft(np.abs(xf) ** 2, axis=1)[:, :FS + 1]
    ac = ac / (ac[:, :1] + 1e-9)
    rhy = ac[:, 13:FS + 1].max(1)
    scal = [np.log(ll + 1e-6), np.log(np.sqrt(v0)), mob, comp, skew(x, axis=1), np.log(kurtosis(x, axis=1) + 3.5),
            zc, np.sign(ne) * np.log1p(np.abs(ne)), ent, peak, peakfrac, cent, sll.std(1), sll.max(1) - sll.mean(1), rhy,
            np.log(np.abs(x).max(1) + 1e-6)]
    per_ch = np.concatenate([f[0], f[1], np.stack(scal, 1)], 1)  # n x K x C
    # cross-channel synchrony
    z = xc / (xc.std(1, keepdims=True) + 1e-9)
    corr = np.einsum("ntc,ntd->ncd", z, z) / T
    iu = np.triu_indices(C, 1)
    ev = np.linalg.eigvalsh(corr)
    glob = np.stack([np.abs(corr[:, iu[0], iu[1]]).mean(1), ev[:, -1] / C, ev[:, -2] / C,
                     -(ev / C * np.log(np.clip(ev / C, 1e-9, None))).sum(1)], 1)
    return per_ch.astype(np.float32), glob.astype(np.float32)


def raw_features(X):
    P, G = [], []
    for s in range(0, len(X), 400):
        a, b = chunk_features(np.asarray(X[s:s + 400], dtype=np.float64))
        P.append(a); G.append(b)
    return np.concatenate(P), np.concatenate(G)


def features(X, groups):
    P, G = raw_features(X)  # n x K x C, n x 4
    R = np.empty_like(P); RG = np.empty_like(G)
    for g in np.unique(groups):
        i = groups == g
        med = np.median(P[i], 0); iqr = np.subtract(*np.percentile(P[i], [75, 25], 0)) + 1e-3
        R[i] = (P[i] - med) / iqr
        medg = np.median(G[i], 0); iqg = np.subtract(*np.percentile(G[i], [75, 25], 0)) + 1e-3
        RG[i] = (G[i] - medg) / iqg
    n = len(P)
    srt = np.sort(R, axis=2)
    pooled = np.concatenate([R.mean(2), R.std(2), srt[:, :, -1], srt[:, :, -3:].mean(2), srt[:, :, 0], np.median(R, 2),
                             P.mean(2)], 1)
    asym = np.stack([np.abs(R[:, :, a] - R[:, :, b]) for a, b in PAIRS_LR], 2).mean(2)
    return np.concatenate([pooled, asym, R.reshape(n, -1), G, RG], 1)


LR_SWAP = [12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3, 16, 17]


def normalise(X, groups):
    out = np.empty(X.shape, np.float32)
    for g in np.unique(groups):
        i = np.flatnonzero(groups == g)
        sd = np.median(np.asarray(X[i]).std(1), 0) + 1e-3  # per channel, the person's usual amplitude
        for s in range(0, len(i), 1000):
            j = i[s:s + 1000]
            x = np.asarray(X[j], dtype=np.float32)
            out[j] = (x - x.mean(1, keepdims=True)) / sd
    out = np.clip(out, -50, 50)
    return np.ascontiguousarray(out.reshape(len(out), 640, 2, out.shape[2]).mean(2))


class Net(nn.Module):
    def __init__(self, w=24):
        super().__init__()
        L = []
        c = 1
        for co, k in ((w, 7), (2 * w, 7), (2 * w, 5), (3 * w, 5), (3 * w, 3)):
            L += [nn.Conv1d(c, co, k, stride=2, padding=k // 2, bias=False), nn.BatchNorm1d(co), nn.GELU()]
            c = co
        self.enc = nn.Sequential(*L)
        self.ch = nn.Sequential(nn.Linear(2 * c, 128), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(3 * 128, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):  # B x T x C
        B, T, C = x.shape
        h = self.enc(x.permute(0, 2, 1).reshape(B * C, 1, T))
        h = torch.cat([h.mean(2), h.amax(2)], 1)
        h = self.ch(h).view(B, C, -1)
        h = torch.cat([h.mean(1), h.amax(1), h.std(1)], 1)
        return self.head(h).squeeze(1)


def train_predict(Xtr, ytr, Xte, seed, epochs=14, bs=64):
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    steps = epochs * (len(ytr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    pos = np.flatnonzero(ytr == 1); neg = np.flatnonzero(ytr == 0)
    pw = torch.tensor(len(neg) / max(len(pos), 1))
    for ep in range(epochs):
        net.train()
        order = rng.permutation(len(ytr))
        for b in range(len(ytr) // bs):
            j = order[b * bs:(b + 1) * bs]
            x = Xtr[j].copy()
            if rng.rand() < 0.5: x = -x
            sw = rng.rand(len(j)) < 0.5
            x[sw] = x[sw][:, :, LR_SWAP]
            sh = rng.randint(0, 640); x = np.roll(x, sh, axis=1)
            x *= np.exp(rng.randn(len(j), 1, 1) * 0.15).astype(np.float32)
            xb = torch.from_numpy(x); yb = torch.from_numpy(ytr[j].astype(np.float32))
            loss = F.binary_cross_entropy_with_logits(net(xb), yb, pos_weight=pw.sqrt())
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(Xte), 256):
            xb = torch.from_numpy(Xte[s:s + 256])
            out.append(((net(xb) + net(-xb) + net(xb[:, :, LR_SWAP])) / 3).numpy())
    return np.concatenate(out)


def predict(X_train, y_train, X_test, channels, groups_train, groups_test):
    y_train = np.asarray(y_train).astype(np.int64)
    Ftr, Fte = features(X_train, groups_train), features(X_test, groups_test)
    Ftr, Fte = np.nan_to_num(Ftr, posinf=0, neginf=0), np.nan_to_num(Fte, posinf=0, neginf=0)
    gb = np.zeros(len(Fte))
    for seed in range(3):
        m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=40,
                                           l2_regularization=1.0, max_features=0.5, class_weight="balanced", random_state=seed)
        gb += m.fit(Ftr, y_train).predict_proba(Fte)[:, 1]
    et = ExtraTreesClassifier(500, min_samples_leaf=5, max_features=0.2, class_weight="balanced_subsample", n_jobs=4,
                              random_state=0).fit(Ftr, y_train).predict_proba(Fte)[:, 1]
    cnn = train_predict(normalise(X_train, groups_train), y_train, normalise(X_test, groups_test), seed=0)
    s = rankdata(gb) + rankdata(et) + rankdata(cnn)
    for g in np.unique(groups_test):
        i = groups_test == g
        s[i] -= np.median(s[i])
    return s
