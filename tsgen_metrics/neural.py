"""Neural (GPU) generation-quality metrics: Context-FID, Discriminative, Predictive.

Conventions follow Diffusion-TS (Utils/{context_fid,discriminative_metric,
predictive_metric}.py) adapted to PyTorch with fixed seeds for reproducibility.

All inputs are float32 arrays shaped ``(N, T, C)``. Heavy work runs on the
device chosen by the driver (GPU 4). Nets are intentionally small and trained
for few epochs with a large batch to keep the run fast while remaining faithful.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy import linalg


def _seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _to_tensor(x, device):
    return torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)


# --------------------------------------------------------------------------- #
# 1. Context-FID
# --------------------------------------------------------------------------- #
class _TemporalConvEncoder(nn.Module):
    """Small unsupervised temporal-conv encoder (TS2Vec fallback).

    TS2Vec is heavy to train; per the task brief we use a documented dilated
    temporal-conv encoder trained with a simple temporal-consistency objective
    (predict a masked future segment's pooled embedding from the past). It maps
    a window (T, C) -> a fixed embedding of size ``embed_dim``. Trained ONLY on
    real data, then used to embed both real and generated for FID.
    """

    def __init__(self, in_ch: int, embed_dim: int = 64):
        super().__init__()
        h = 64
        self.inp = nn.Conv1d(in_ch, h, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([
            nn.Conv1d(h, h, kernel_size=3, padding=d, dilation=d)
            for d in (1, 2, 4, 8)
        ])
        self.act = nn.GELU()
        self.head = nn.Linear(h, embed_dim)
        # Predictor head for the self-supervised temporal-consistency objective
        # (predict the pooled future from the past embedding). Constructed up
        # front (not lazily inside the training loop) so all params exist before
        # the optimizer is built. Only used during training, not for embedding.
        self.pred = nn.Linear(embed_dim, in_ch)

    def features(self, x):  # x: (B, T, C)
        z = x.transpose(1, 2)  # (B, C, T)
        z = self.act(self.inp(z))
        for blk in self.blocks:
            z = z + self.act(blk(z))
        return z  # (B, h, T)

    def embed(self, x):
        z = self.features(x)
        pooled = z.mean(dim=2)  # global average pool over time
        return self.head(pooled)  # (B, embed_dim)


def _train_encoder(real, device, embed_dim, epochs, batch, seed):
    _seed_all(seed)
    in_ch = real.shape[2]
    enc = _TemporalConvEncoder(in_ch, embed_dim).to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
    data = _to_tensor(real, device)
    n, T, _ = data.shape
    half = T // 2
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            xb = data[idx]
            # temporal-consistency: embed of first half should predict pooled
            # raw feature of the second half (simple self-supervised target).
            past = xb[:, :half, :]
            fut = xb[:, half:, :]
            emb_past = enc.embed(past)
            target = fut.mean(dim=1).detach()  # (B, C)
            # predict future mean from a linear map on the embedding
            pred = enc.pred(emb_past)
            loss = ((pred - target) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    enc.eval()
    return enc


def _embed_all(enc, x, device, batch=512):
    out = []
    data = _to_tensor(x, device)
    with torch.no_grad():
        for s in range(0, data.shape[0], batch):
            out.append(enc.embed(data[s:s + batch]).cpu().numpy())
    return np.concatenate(out, axis=0)


def _frechet_distance(mu1, sig1, mu2, sig2):
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sig1 @ sig2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(sig1 + sig2 - 2.0 * covmean))


def context_fid(real, fake, device, embed_dim=64, epochs=20, batch=256,
                seed=0) -> dict:
    """Context-FID: Frechet distance in a temporal-encoder embedding space.

    Encoder = dilated temporal-conv (TS2Vec fallback, documented), trained
    unsupervised on REAL data only, then both sets are embedded and the
    Frechet distance between the two Gaussians (mean, cov) is reported.
    Lower is better.
    """
    enc = _train_encoder(real, device, embed_dim, epochs, batch, seed)
    er = _embed_all(enc, real, device)
    ef = _embed_all(enc, fake, device)
    # Scale-normalise embeddings (z-score per dim) so the Frechet distance does
    # not depend on the encoder's raw output magnitude. Use REAL-only stats: with
    # POOLED (real+fake) stats the per-dim mean/scale OFFSET between the two sets
    # is divided out — exactly the discrepancy FID is meant to capture — which
    # deflates the score. Real-only standardisation keeps the footing scale-free
    # while preserving any real-vs-fake shift in the standardised space.
    mu = er.mean(0)
    sd = er.std(0) + 1e-8
    er = (er - mu) / sd
    ef = (ef - mu) / sd
    mu_r, sig_r = er.mean(0), np.cov(er, rowvar=False)
    mu_f, sig_f = ef.mean(0), np.cov(ef, rowvar=False)
    value = _frechet_distance(mu_r, sig_r, mu_f, sig_f)
    return {
        "value": value,
        "lower_is_better": True,
        "definition": "Frechet distance between real and generated embeddings (z-scored per dim using REAL stats) from a dilated temporal-conv encoder (TS2Vec proxy) trained unsupervised on real data.",
        "config": {"encoder": "dilated_temporal_conv_proxy", "embed_norm": "zscore_per_dim_real",
                   "embed_dim": embed_dim,
                   "encoder_epochs": epochs, "batch": batch, "seed": seed},
    }


# --------------------------------------------------------------------------- #
# 3. Discriminative score
# --------------------------------------------------------------------------- #
class _GRUClassifier(nn.Module):
    def __init__(self, in_ch, hidden):
        super().__init__()
        self.gru = nn.GRU(in_ch, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        _, h = self.gru(x)
        return self.fc(h[-1]).squeeze(-1)  # logits (B,)


def discriminative_score(real, fake, device, epochs=15, batch=256, seed=0,
                         test_frac=0.2) -> dict:
    """Discriminative score: |0.5 - test accuracy| of a GRU real/fake classifier.

    Post-hoc GRU binary classifier (real=1, fake=0), trained on a stratified
    train split and evaluated on a held-out test split. Lower is better
    (0 => classifier is at chance => indistinguishable). Following Diffusion-TS,
    hidden = max(in_ch//2, 8). Equal real/fake counts are assumed by the driver.
    """
    _seed_all(seed)
    in_ch = real.shape[2]
    hidden = max(in_ch // 2, 8)

    r = np.asarray(real, dtype=np.float32)
    f = np.asarray(fake, dtype=np.float32)
    rng = np.random.default_rng(seed)

    def split(a):
        n = a.shape[0]
        idx = rng.permutation(n)
        n_test = int(n * test_frac)
        return a[idx[n_test:]], a[idx[:n_test]]

    r_tr, r_te = split(r)
    f_tr, f_te = split(f)
    X_tr = np.concatenate([r_tr, f_tr]); y_tr = np.concatenate([np.ones(len(r_tr)), np.zeros(len(f_tr))])
    X_te = np.concatenate([r_te, f_te]); y_te = np.concatenate([np.ones(len(r_te)), np.zeros(len(f_te))])

    Xtr = _to_tensor(X_tr, device); ytr = _to_tensor(y_tr, device)
    Xte = _to_tensor(X_te, device); yte = _to_tensor(y_te, device)

    model = _GRUClassifier(in_ch, hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    n = Xtr.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        model.train()
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            opt.zero_grad()
            loss = lossf(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        preds = []
        for s in range(0, Xte.shape[0], 512):
            preds.append((torch.sigmoid(model(Xte[s:s + 512])) > 0.5).float())
        pred = torch.cat(preds)
        acc = float((pred == yte).float().mean().item())
    value = abs(0.5 - acc)
    return {
        "value": value,
        "lower_is_better": True,
        "definition": "|0.5 - test accuracy| of a GRU classifier trained to tell real from generated (0 = indistinguishable).",
        "config": {"hidden": hidden, "epochs": epochs, "batch": batch,
                   "test_frac": test_frac, "seed": seed, "test_accuracy": acc},
    }


# --------------------------------------------------------------------------- #
# 4. Predictive score (TSTR)
# --------------------------------------------------------------------------- #
class _GRUPredictor(nn.Module):
    def __init__(self, in_ch, hidden, out_ch):
        super().__init__()
        self.gru = nn.GRU(in_ch, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, out_ch)

    def forward(self, x):  # x: (B, T-1, in_ch)
        out, _ = self.gru(x)
        return self.fc(out)  # (B, T-1, out_ch)


def predictive_score(real, fake, device, epochs=15, batch=256, seed=0) -> dict:
    """Predictive score (TSTR): one-step-ahead MAE, trained on fake, tested on real.

    Following Diffusion-TS: a GRU sees features [0..C-2] at each step and
    predicts the LAST feature at the NEXT step. Train on generated data,
    evaluate MAE on real data. Lower is better. For single-channel data we fall
    back to next-step prediction of the same channel from its own past.
    """
    _seed_all(seed)
    C = real.shape[2]
    hidden = max(C // 2, 8)
    multichannel = C > 1
    in_ch = C - 1 if multichannel else 1
    out_ch = 1

    def make_xy(a):
        a = np.asarray(a, dtype=np.float32)
        if multichannel:
            X = a[:, :-1, :-1]          # all but last feature, steps 0..T-2
            Y = a[:, 1:, -1:]           # last feature, steps 1..T-1
        else:
            X = a[:, :-1, :]            # self, past
            Y = a[:, 1:, :]             # self, next
        return X, Y

    Xf, Yf = make_xy(fake)
    Xr, Yr = make_xy(real)
    Xf = _to_tensor(Xf, device); Yf = _to_tensor(Yf, device)
    Xr = _to_tensor(Xr, device); Yr = _to_tensor(Yr, device)

    model = _GRUPredictor(in_ch, hidden, out_ch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.L1Loss()
    n = Xf.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        model.train()
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            opt.zero_grad()
            loss = lossf(model(Xf[idx]), Yf[idx])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        errs = []
        for s in range(0, Xr.shape[0], 512):
            p = model(Xr[s:s + 512])
            errs.append(torch.abs(p - Yr[s:s + 512]).mean().item() * min(512, Xr.shape[0] - s))
        mae = float(sum(errs) / Xr.shape[0])
    return {
        "value": mae,
        "lower_is_better": True,
        "definition": "TSTR one-step-ahead MAE: GRU trained on generated to predict the next-step last feature, evaluated on real data.",
        "config": {"hidden": hidden, "epochs": epochs, "batch": batch, "seed": seed,
                   "task": "multichannel_last_feature" if multichannel else "single_channel_next_step"},
    }
