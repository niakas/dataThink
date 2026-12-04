"""Mô hình cơ sở (baseline). Lý thuyết: docs/models/01_naive_baselines.md

Mọi mô hình "xịn" PHẢI thắng được các baseline này thì mới đáng tin.
"""
from __future__ import annotations

import numpy as np

from .base import BaseModel


class ZeroReturn(BaseModel):
    """Bước ngẫu nhiên (random walk): giá ngày mai = giá hôm nay -> dự báo lợi suất = 0."""

    name, family, doc = "naive_zero", "naive", "docs/models/01_naive_baselines.md"

    def fit(self, ds, train_idx, as_of):
        return self

    def predict(self, ds, idx):
        return np.zeros(len(idx))


class HistoricalMean(BaseModel):
    """Random walk có drift: lợi suất kỳ vọng = trung bình lịch sử × h."""

    name, family, doc = "naive_mean", "naive", "docs/models/01_naive_baselines.md"

    def __init__(self, lookback: int = 756):
        self.lookback = lookback

    def fit(self, ds, train_idx, as_of):
        r = ds.r.to_numpy()[max(0, as_of + 1 - self.lookback) : as_of + 1]
        self.mu_ = float(np.mean(r)) * ds.horizon
        return self

    def predict(self, ds, idx):
        return np.full(len(idx), self.mu_)


class NaiveMomentum(BaseModel):
    """Quán tính đơn giản: lợi suất h ngày tới = k × lợi suất h ngày vừa qua (k ước lượng từ dữ liệu train)."""

    name, family, doc = "naive_momentum", "naive", "docs/models/01_naive_baselines.md"

    def fit(self, ds, train_idx, as_of):
        past = self._past(ds)[train_idx]
        y = ds.y.to_numpy()[train_idx]
        denom = float(np.dot(past, past)) or 1.0
        self.k_ = float(np.clip(np.dot(past, y) / denom, -1, 1))
        return self

    def _past(self, ds):
        c = np.log(ds.prices["close"].to_numpy())
        h = ds.horizon
        out = np.zeros_like(c)
        out[h:] = c[h:] - c[:-h]
        return out

    def predict(self, ds, idx):
        return self.k_ * self._past(ds)[idx]
