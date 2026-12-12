"""Ensemble of four small 1D ResNets on the raw 12 leads (builds on gregorybartolo-resnet1d).

Each network trains on random 2.5 s crops and scores a test ECG by averaging sliding 2.5 s windows
(the crop-and-aggregate scheme of Strodthoff et al. 2021). The four differ by seed, kernel size and
mixup; their probabilities are averaged. CPU only.

The run times its first batches and trains as many of the four networks as fit in the budget
(all four on a GitHub runner), so it stays inside the 45-minute limit."""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CROP, BATCH, MAX_EPOCHS, LR, WD = 250, 128, 20, 3e-3, 1e-2
TRAIN_BUDGET = 34 * 60  # seconds for all training loops
# (seed, kernel size, mixup alpha) of each network, in the order they are trained
MEMBERS = [(0, 7, 0.0), (1, 9, 0.0), (2, 7, 0.4), (3, 7, 0.0)]


def conv(ci, co, k, s=1):
    return nn.Sequential(nn.Conv1d(ci, co, k, s, k // 2, bias=False), nn.BatchNorm1d(co))


class Block(nn.Module):
    def __init__(self, ci, co, k, s):
        super().__init__()
        self.c1, self.c2 = conv(ci, co, k, s), conv(co, co, k)
        nn.init.zeros_(self.c2[1].weight)
        self.sc = nn.Identity() if ci == co and s == 1 else nn.Sequential(
            nn.AvgPool1d(s, ceil_mode=True) if s > 1 else nn.Identity(), conv(ci, co, 1))

    def forward(self, x):
        return F.relu(self.c2(F.relu(self.c1(x))) + self.sc(x))


class Net(nn.Module):
    def __init__(self, n_in=12, n_out=5, w=(32, 64, 96, 128), k=7):
        super().__init__()
        self.stem = nn.Sequential(conv(n_in, 32, k, 2), nn.ReLU(), conv(32, 32, k), nn.ReLU(), conv(32, w[0], k), nn.ReLU())
        blocks, ci = [], w[0]
        for i, co in enumerate(w):
            blocks.append(Block(ci, co, k, 2 if i > 0 else 1))
            ci = co
        self.body = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * ci, n_out))

    def forward(self, x):
        x = self.body(self.stem(x))
        return self.head(torch.cat([x.mean(-1), x.amax(-1)], 1))


def train_one(Xtr, y, seed, k, mixup, epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n, T = len(Xtr), Xtr.shape[-1]
    per_epoch = n // BATCH
    model = Net(n_out=y.shape[1], k=k)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=epochs * per_epoch, pct_start=0.2)
    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(per_epoch):
            idx = perm[i * BATCH:(i + 1) * BATCH]
            s = rng.integers(0, T - CROP + 1, len(idx))
            xb = torch.stack([Xtr[j, :, a:a + CROP] for j, a in zip(idx, s)])
            yb = y[idx]
            if mixup:
                lam = float(rng.beta(mixup, mixup))
                pi = torch.from_numpy(rng.permutation(len(idx)))
                xb, yb = lam * xb + (1 - lam) * xb[pi], lam * yb + (1 - lam) * yb[pi]
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    model.eval()
    return model


def score(model, Xte):
    T = Xte.shape[-1]
    starts = range(0, T - CROP + 1, CROP // 2)
    out = []
    with torch.no_grad():
        for i in range(0, len(Xte), 256):
            xb = Xte[i:i + 256]
            out.append(torch.stack([torch.sigmoid(model(xb[..., s:s + CROP])) for s in starts]).mean(0))
    return torch.cat(out).numpy().astype(np.float64)


def predict(X_train, y_train, X_test, leads):
    torch.set_num_threads(4)
    Xtr = np.nan_to_num(X_train).transpose(0, 2, 1)
    Xte = np.nan_to_num(X_test).transpose(0, 2, 1)
    mu, sd = Xtr.mean((0, 2), keepdims=True), Xtr.std((0, 2), keepdims=True) + 1e-6
    Xtr = torch.from_numpy(((Xtr - mu) / sd).astype(np.float32))
    Xte = torch.from_numpy(((Xte - mu) / sd).astype(np.float32))
    y = torch.from_numpy(y_train.astype(np.float32))
    per_epoch = len(Xtr) // BATCH

    # Time a few steps on a throwaway network, then decide how many members fit in the budget.
    probe = Net(n_out=y.shape[1])
    popt = torch.optim.AdamW(probe.parameters(), lr=LR)
    rng = np.random.default_rng(0)
    for i in range(12):
        if i == 2:
            t0 = time.time()
        idx = rng.integers(0, len(Xtr), BATCH)
        xb = torch.stack([Xtr[j, :, :CROP] for j in idx])
        loss = F.binary_cross_entropy_with_logits(probe(xb), y[idx])
        popt.zero_grad(); loss.backward(); popt.step()
    epoch_s = (time.time() - t0) / 10 * per_epoch * 1.15
    del probe, popt
    n_members = int(min(len(MEMBERS), TRAIN_BUDGET // (MAX_EPOCHS * epoch_s)))
    epochs = MAX_EPOCHS if n_members >= 1 else int(max(4, TRAIN_BUDGET // epoch_s))
    n_members = max(1, n_members)
    print(f"~{epoch_s:.0f} s per epoch: {n_members} networks of {epochs} epochs", flush=True)

    preds = []
    for seed, k, mixup in MEMBERS[:n_members]:
        preds.append(score(train_one(Xtr, y, seed, k, mixup, epochs), Xte))
    return np.mean(preds, 0)
