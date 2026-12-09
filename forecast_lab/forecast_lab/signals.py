"""Biến dự báo thành gợi ý MUA / GIỮ / TRÁNH. Lý thuyết: docs/11_tin_hieu_va_xep_hang.md

KHÔNG PHẢI LỜI KHUYÊN ĐẦU TƯ. Đây là công cụ nghiên cứu/học tập.

Quy trình cho mỗi mã:
1. Từ kết quả backtest, chọn top-k mô hình có IC > 0 (dự báo có tương quan dương với thực tế).
2. Huấn luyện lại các mô hình đó trên toàn bộ dữ liệu, dự báo lợi suất h ngày tới tính từ phiên gần nhất.
3. Gộp (ensemble) theo trọng số IC.
4. (Tuỳ chọn) trộn với "quan điểm" chủ quan của bạn (view), kiểu Black-Litterman đơn giản.
5. Chuẩn hoá theo rủi ro: score = lợi suất kỳ vọng / độ biến động dự báo (giống Sharpe kỳ vọng).
6. Xếp hạng theo score và gán nhãn hành động.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from . import models as M
from .features import Dataset

DISCLAIMER = (
    "⚠️ CẢNH BÁO: Kết quả chỉ mang tính tham khảo/học tập, KHÔNG phải khuyến nghị đầu tư. "
    "Giá tài sản gần như ngẫu nhiên trong ngắn hạn; hiệu quả trong quá khứ không đảm bảo tương lai. "
    "Hãy tự chịu trách nhiệm với quyết định của mình, quản lý rủi ro và không dùng đòn bẩy dựa trên công cụ này."
)


@dataclass
class View:
    """Quan điểm chủ quan: kỳ vọng lợi suất (%) trong h ngày, và mức tin cậy 0..1 (trọng số khi trộn)."""

    expected_pct: float
    confidence: float = 0.3


def parse_views(items: list[str] | None) -> dict[str, View]:
    """Cú pháp: 'GC=F:+3:0.4' = vàng kỳ vọng +3% trong h ngày, tin cậy 40%."""
    out = {}
    for it in items or []:
        parts = it.split(":")
        out[parts[0]] = View(float(parts[1]), float(parts[2]) if len(parts) > 2 else 0.3)
    return out


def _vol_forecast(ds: Dataset, i: int) -> float:
    try:
        g = M.create("garch").fit(ds, np.arange(i - ds.horizon + 1), i)
        v = float(g.predict_vol(ds, np.array([i]))[0])
        if np.isfinite(v) and v > 0:
            return v
    except Exception:
        pass
    return float(ds.r.iloc[-60:].std() * np.sqrt(ds.horizon))


def signal_for_ticker(ds: Dataset, table: pd.DataFrame, top_k: int = 3, view: View | None = None,
                      buy_thr: float = 0.25, sell_thr: float = -0.25) -> dict:
    t = table[(table.ticker == ds.ticker) & ~table.model.str.startswith("naive_zero")].copy()
    t = t[t.ic > 0].sort_values("ic", ascending=False).head(top_k)
    if t.empty:  # không mô hình nào có kỹ năng -> dùng drift lịch sử, gắn cờ yếu
        t = table[(table.ticker == ds.ticker) & (table.model == "naive_mean")].assign(ic=1e-6)

    last = ds.n - 1  # phiên gần nhất (chưa có nhãn)
    lab = np.flatnonzero(ds.labeled_mask())
    preds, weights, used = [], [], []
    for _, row in t.iterrows():
        try:
            m = M.create(row.model).fit(ds, lab, last)
            preds.append(float(m.predict(ds, np.array([last]))[0]))
            weights.append(max(row.ic, 1e-6))
            used.append(row.model)
        except Exception as e:
            print(f"  [lỗi] dự báo {ds.ticker}/{row.model}: {e}")
    model_ret = float(np.average(preds, weights=weights)) if preds else 0.0
    exp_ret = model_ret
    if view is not None:
        exp_ret = (1 - view.confidence) * model_ret + view.confidence * np.log1p(view.expected_pct / 100)

    vol = _vol_forecast(ds, last)
    score = exp_ret / vol if vol > 0 else 0.0
    best = t.iloc[0]
    skill_ok = bool(best.ic > 0.02 and (best.get("hit_rate", 0.5) or 0.5) > 0.5)
    if score >= buy_thr:
        action = "MUA" if skill_ok else "MUA (tín hiệu yếu)"
    elif score <= sell_thr:
        action = "TRÁNH/BÁN" if skill_ok else "TRÁNH (tín hiệu yếu)"
    else:
        action = "GIỮ/THEO DÕI"
    return {
        "ticker": ds.ticker, "date": ds.X.index[last].date(), "close": float(ds.prices["close"].iloc[-1]),
        "horizon_days": ds.horizon, "exp_return_pct": 100 * (np.exp(exp_ret) - 1),
        "model_return_pct": 100 * (np.exp(model_ret) - 1), "vol_pct": 100 * vol, "score": score,
        "prob_up": float(stats.norm.cdf(score)), "action": action, "models": ",".join(used),
        "best_ic": float(best.ic), "best_hit": float(best.get("hit_rate", np.nan)),
        "best_strat_sharpe": float(best.get("strat_sharpe", np.nan)),
    }


def rank(signals: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(signals).sort_values("score", ascending=False).reset_index(drop=True)
    df.index += 1
    return df
