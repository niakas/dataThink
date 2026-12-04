"""Chỉ số đánh giá. Lý thuyết: docs/10_backtest_va_metrics.md

Hai nhóm:
1. Độ chính xác dự báo: RMSE, MAE, R²_OOS (so với dự báo 0), Hit rate (đúng chiều), IC (tương quan hạng)
2. Hiệu quả giao dịch giả lập: lợi nhuận năm, Sharpe, Max Drawdown, so với Mua & Giữ
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, h: int) -> tuple[float, float]:
    """DM test: H0 hai dự báo chính xác như nhau (loss = sai số bình phương).
    stat < 0 nghĩa là mô hình 1 tốt hơn. Phương sai HAC (Newey-West, trễ h-1) do nhãn chồng lấn."""
    d = e1**2 - e2**2
    n = len(d)
    if n < 30 or np.allclose(d, 0):
        return np.nan, np.nan
    dc = d - d.mean()
    var = dc @ dc / n
    for k in range(1, h):
        var += 2 * (1 - k / h) * (dc[k:] @ dc[:-k]) / n
    stat = d.mean() / np.sqrt(max(var, 1e-20) / n)
    return float(stat), float(2 * (1 - stats.norm.cdf(abs(stat))))


def strategy_returns(pred: np.ndarray, next_ret: np.ndarray, mode: str = "long_only", cost_bps: float = 10.0, thr: float = 0.0):
    """Mô phỏng: cuối ngày t xem dự báo, nắm giữ vị thế trong ngày t+1.
    long_only: mua nếu dự báo > thr, ngược lại cầm tiền. long_short: +1/-1."""
    if mode == "long_short":
        pos = np.where(pred > thr, 1.0, np.where(pred < -thr, -1.0, 0.0))
    else:
        pos = (pred > thr).astype(float)
    turnover = np.abs(np.diff(pos, prepend=0.0))
    return pos * next_ret - turnover * cost_bps / 1e4, pos


def perf_stats(daily: np.ndarray) -> dict:
    daily = np.nan_to_num(daily)
    eq = np.exp(np.cumsum(daily))
    dd = eq / np.maximum.accumulate(eq) - 1
    ann_ret = float(np.exp(daily.mean() * TRADING_DAYS) - 1)
    ann_vol = float(daily.std() * np.sqrt(TRADING_DAYS))
    return {"ann_return": ann_ret, "ann_vol": ann_vol,
            "sharpe": float(daily.mean() / daily.std() * np.sqrt(TRADING_DAYS)) if daily.std() > 0 else 0.0,
            "max_drawdown": float(dd.min())}


def evaluate(preds: pd.DataFrame, horizon: int, cost_bps: float = 10.0, mode: str = "long_only") -> pd.DataFrame:
    """Bảng so sánh mô hình cho từng mã."""
    out = []
    for (ticker, model), g in preds.groupby(["ticker", "model"], sort=False):
        g = g.dropna(subset=["actual", "next_ret"])
        p, a = g["pred"].to_numpy(), g["actual"].to_numpy()
        e = a - p
        nz = p != 0
        rec = {
            "ticker": ticker, "model": model, "n": len(g),
            "rmse": float(np.sqrt(np.mean(e**2))), "mae": float(np.mean(np.abs(e))),
            "r2_oos": float(1 - np.sum(e**2) / np.sum(a**2)),
            "hit_rate": float(np.mean(np.sign(p[nz]) == np.sign(a[nz]))) if nz.sum() > 20 else np.nan,
            "ic": float(stats.spearmanr(p, a).statistic) if np.std(p) > 0 else np.nan,
        }
        base = preds[(preds.ticker == ticker) & (preds.model == "naive_zero")]
        if model != "naive_zero" and len(base):
            b = base.set_index("date")["actual"].reindex(g["date"]).to_numpy()
            rec["dm_stat"], rec["dm_pvalue"] = diebold_mariano(e, b, horizon)
        sr, pos = strategy_returns(p, g["next_ret"].to_numpy(), mode=mode, cost_bps=cost_bps)
        ps = perf_stats(sr)
        rec.update({f"strat_{k}": v for k, v in ps.items()})
        rec["exposure"] = float(np.mean(np.abs(pos)))
        rec["bh_sharpe"] = perf_stats(g["next_ret"].to_numpy())["sharpe"]
        rec["bh_ann_return"] = perf_stats(g["next_ret"].to_numpy())["ann_return"]
        out.append(rec)
    return pd.DataFrame(out)


def leaderboard(table: pd.DataFrame, by: str = "ic") -> pd.DataFrame:
    """Xếp hạng mô hình gộp qua mọi mã (trung bình)."""
    cols = ["rmse", "r2_oos", "hit_rate", "ic", "strat_sharpe", "strat_ann_return", "strat_max_drawdown", "bh_sharpe"]
    lb = table.groupby("model")[cols].mean()
    lb["n_tickers"] = table.groupby("model").size()
    lb["dm_win_share"] = table.assign(w=(table.get("dm_stat", np.nan) < -1.96)).groupby("model")["w"].mean()
    return lb.sort_values(by, ascending=by in ("rmse",))
