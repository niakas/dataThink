"""Mô hình học sâu trên chuỗi (cần `pip install torch`).

LSTM        : docs/models/06_neural_networks.md
Transformer : docs/models/07_transformer.md

Đầu vào: cửa sổ `window` ngày gần nhất của ma trận feature (đã chuẩn hoá theo thống kê
của tập train). Đầu ra: lợi suất log h ngày tới (đã chia độ lệch chuẩn).
"""
from __future__ import annotations

import numpy as np

from .base import BaseModel


def _torch():
    import torch
    from torch import nn

    return torch, nn


class _SeqModel(BaseModel):
    family = "deep"

    def __init__(self, window: int = 30, hidden: int = 32, epochs: int = 40, lr: float = 1e-3, seed: int = 0):
        self.window, self.hidden, self.epochs, self.lr, self.seed = window, hidden, epochs, lr, seed

    def build(self, n_feat):
        raise NotImplementedError

    def _windows(self, Xs, idx):
        w = self.window
        idx = np.asarray(idx)
        idx = idx[idx >= w - 1]
        return np.stack([Xs[i - w + 1 : i + 1] for i in idx]).astype(np.float32), idx

    def fit(self, ds, train_idx, as_of):
        torch, nn = _torch()
        torch.manual_seed(self.seed)
        torch.set_num_threads(4)
        X = ds.X.to_numpy()
        tr = X[train_idx]
        self.mu_, self.sd_ = tr.mean(0), tr.std(0) + 1e-8
        Xs = np.clip((X - self.mu_) / self.sd_, -5, 5)
        xw, kept = self._windows(Xs, train_idx)
        y = ds.y.to_numpy()[kept]
        self.ys_ = float(np.std(y)) or 1.0
        y = (y / self.ys_).astype(np.float32)
        n_val = max(50, int(0.15 * len(y)))
        xt, yt = torch.from_numpy(xw[:-n_val]), torch.from_numpy(y[:-n_val])
        xv, yv = torch.from_numpy(xw[-n_val:]), torch.from_numpy(y[-n_val:])

        self.net_ = self.build(X.shape[1])
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=1e-3)
        loss_fn = nn.HuberLoss()
        best, best_state, patience = np.inf, None, 0
        for _ in range(self.epochs):
            self.net_.train()
            perm = torch.randperm(len(yt))
            for b in range(0, len(perm), 64):
                j = perm[b : b + 64]
                opt.zero_grad()
                loss = loss_fn(self.net_(xt[j]).squeeze(-1), yt[j])
                loss.backward()
                nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                opt.step()
            self.net_.eval()
            with torch.no_grad():
                v = loss_fn(self.net_(xv).squeeze(-1), yv).item()
            if v < best - 1e-5:
                best, patience = v, 0
                best_state = {k: t.clone() for k, t in self.net_.state_dict().items()}
            else:
                patience += 1
                if patience >= 6:  # early stopping
                    break
        if best_state:
            self.net_.load_state_dict(best_state)
        return self

    def predict(self, ds, idx):
        torch, _ = _torch()
        Xs = np.clip((ds.X.to_numpy() - self.mu_) / self.sd_, -5, 5)
        idx = np.asarray(idx)
        out = np.zeros(len(idx))
        xw, kept = self._windows(Xs, idx)
        self.net_.eval()
        with torch.no_grad():
            pred = self.net_(torch.from_numpy(xw)).squeeze(-1).numpy() * self.ys_
        out[np.isin(idx, kept)] = pred
        return out


class LSTMModel(_SeqModel):
    name, doc = "lstm", "docs/models/06_neural_networks.md"

    def build(self, n_feat):
        torch, nn = _torch()
        hidden = self.hidden

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(n_feat, hidden, batch_first=True)
                self.drop = nn.Dropout(0.2)
                self.head = nn.Linear(hidden, 1)

            def forward(self, x):
                h, _ = self.lstm(x)
                return self.head(self.drop(h[:, -1]))

        return Net()


class TransformerModel(_SeqModel):
    name, doc = "transformer", "docs/models/07_transformer.md"

    def build(self, n_feat):
        torch, nn = _torch()
        d, w = self.hidden, self.window

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.inp = nn.Linear(n_feat, d)
                self.pos = nn.Parameter(torch.zeros(1, w, d))  # positional embedding học được
                layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=2 * d, dropout=0.2, batch_first=True)
                self.enc = nn.TransformerEncoder(layer, num_layers=2)
                self.head = nn.Linear(d, 1)

            def forward(self, x):
                z = self.enc(self.inp(x) + self.pos[:, : x.shape[1]])
                return self.head(z[:, -1])

        return Net()
