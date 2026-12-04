"""Tạo đặc trưng (features) và biến mục tiêu (target).

Nguyên tắc chống "nhìn trước tương lai" (look-ahead bias):
    - Mọi feature tại ngày t chỉ dùng dữ liệu đến hết ngày t.
    - Target tại ngày t = log(close[t+h] / close[t]) = lợi suất log h ngày TỚI.
    - Các dòng cuối (h dòng) không có target -> dùng để dự báo "hôm nay".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def build_features(df: pd.DataFrame, exog: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Bộ feature kỹ thuật phổ biến (momentum, mean-reversion, volatility, volume).

    exog: dict {tên: DataFrame giá} của tài sản liên quan (vd ^VIX, DX-Y.NYB cho vàng);
          sẽ thêm lợi suất 1/5/20 ngày của chúng làm feature.
    """
    c = df["close"]
    lr = np.log(c).diff()
    f = pd.DataFrame(index=df.index)

    # Lợi suất trễ (lags) – nắm bắt quán tính/đảo chiều ngắn hạn
    for k in (1, 2, 3, 5, 10, 20):
        f[f"ret_{k}"] = np.log(c / c.shift(k))
    # Momentum trung/dài hạn (bỏ tháng gần nhất kiểu "12-1 momentum")
    f["mom_60"] = np.log(c.shift(5) / c.shift(65))
    f["mom_120_20"] = np.log(c.shift(20) / c.shift(140))
    # Biến động
    for k in (5, 20, 60):
        f[f"vol_{k}"] = lr.rolling(k).std()
    f["vol_ratio"] = f["vol_5"] / f["vol_60"]
    if {"high", "low"}.issubset(df.columns):
        f["hl_range"] = np.log(df["high"] / df["low"]).rolling(5).mean()  # Parkinson-like
    # Khoảng cách tới trung bình động (mean-reversion / trend)
    for k in (20, 50, 200):
        f[f"dist_sma{k}"] = np.log(c / c.rolling(k).mean())
    # Chỉ báo kỹ thuật
    f["rsi_14"] = rsi(c, 14) / 100 - 0.5
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    m20, s20 = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_pctb"] = (c - m20) / (2 * s20)
    f["drawdown_252"] = np.log(c / c.rolling(252, min_periods=60).max())
    # Khối lượng
    if "volume" in df.columns and df["volume"].fillna(0).gt(0).mean() > 0.8:
        lv = np.log1p(df["volume"])
        f["volume_z"] = (lv - lv.rolling(60).mean()) / lv.rolling(60).std()
    # Lịch
    f["dow"] = df.index.dayofweek / 4 - 0.5
    f["month_sin"] = np.sin(2 * np.pi * df.index.month / 12)

    # Tài sản liên quan (exogenous)
    for name, edf in (exog or {}).items():
        ec = edf["close"].reindex(df.index).ffill()
        for k in (1, 5, 20):
            f[f"x_{name}_ret{k}"] = np.log(ec / ec.shift(k))

    return f.replace([np.inf, -np.inf], np.nan)


@dataclass
class Dataset:
    """Gói dữ liệu cho một mã, căn chỉnh theo ngày."""

    ticker: str
    prices: pd.DataFrame
    X: pd.DataFrame  # features tại t
    y: pd.Series  # lợi suất log h ngày tới (NaN ở h dòng cuối)
    r: pd.Series  # lợi suất log ngày (r[t] = log(c[t]/c[t-1]))
    horizon: int
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.X)

    def labeled_mask(self) -> np.ndarray:
        return self.y.notna().to_numpy()


def make_dataset(ticker: str, prices: pd.DataFrame, horizon: int = 5, exog=None, warmup: int = 200) -> Dataset:
    feats = build_features(prices, exog)
    c = prices["close"]
    y = np.log(c.shift(-horizon) / c).rename("target")
    r = np.log(c).diff().rename("ret")
    # bỏ giai đoạn khởi động (feature dài như SMA200 chưa có) rồi điền NaN còn sót bằng 0
    feats = feats.iloc[warmup:]
    feats = feats.loc[:, feats.notna().mean() > 0.9].ffill().fillna(0.0)
    idx = feats.index
    return Dataset(ticker, prices.loc[idx], feats, y.loc[idx], r.loc[idx].fillna(0.0), horizon)
