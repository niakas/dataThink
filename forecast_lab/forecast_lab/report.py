"""Xuất kết quả: CSV, báo cáo Markdown, biểu đồ."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import strategy_returns
from .signals import DISCLAIMER


def _fmt(df: pd.DataFrame, pct_cols=(), dec=3) -> str:
    d = df.copy()
    for c in d.columns:
        if c in pct_cols:
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{100 * v:.1f}%")
        elif pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{dec}f}")
    return d.to_markdown()


def equity_chart(preds: pd.DataFrame, path: Path, models: list[str] | None = None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tickers = preds.ticker.unique()
    fig, axes = plt.subplots(len(tickers), 1, figsize=(10, 3.2 * len(tickers)), squeeze=False)
    for ax, tk in zip(axes[:, 0], tickers):
        g0 = preds[preds.ticker == tk]
        ax.set_prop_cycle(color=plt.cm.tab20.colors)
        for mname, g in g0.groupby("model"):
            if models and mname not in models:
                continue
            g = g.dropna(subset=["next_ret"])
            sr, _ = strategy_returns(g.pred.to_numpy(), g.next_ret.to_numpy())
            ax.plot(g.date, np.exp(np.cumsum(sr)), lw=1, label=mname)
        g = g0[g0.model == g0.model.iloc[0]].dropna(subset=["next_ret"])
        ax.plot(g.date, np.exp(np.cumsum(g.next_ret)), color="black", lw=1.8, label="Mua & Giữ")
        ax.set_title(f"{tk}: giá trị danh mục giả lập (long-only, phí 10bps)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_report(out_dir: Path, table: pd.DataFrame, lb: pd.DataFrame, sig: pd.DataFrame | None, args_txt: str):
    lines = ["# Báo cáo dự báo & so sánh mô hình", "", f"> {DISCLAIMER}", "", f"Cấu hình: `{args_txt}`", ""]
    if sig is not None and len(sig):
        lines += ["## 1. Xếp hạng gợi ý (mới nhất)", "",
                  "Score = lợi suất kỳ vọng / độ biến động dự báo. prob_up là xác suất tăng ước tính (xấp xỉ chuẩn).", "",
                  _fmt(sig[["ticker", "date", "close", "action", "exp_return_pct", "vol_pct", "score", "prob_up",
                            "models", "best_ic", "best_hit"]], pct_cols=("prob_up", "best_hit"), dec=2), ""]
    lines += ["## 2. Bảng xếp hạng mô hình (trung bình qua các mã)", "",
              "Đọc nhanh: **IC > 0.03** và **hit_rate > 52%** là đáng chú ý; **r2_oos > 0** nghĩa là thắng dự báo 0; "
              "**dm_win_share** = tỷ lệ mã mà mô hình thắng random walk có ý nghĩa thống kê (DM test, 5%).", "",
              _fmt(lb, pct_cols=("hit_rate", "strat_ann_return", "strat_max_drawdown", "dm_win_share"), dec=4), ""]
    lines += ["## 3. Chi tiết từng mã", ""]
    for tk, g in table.groupby("ticker", sort=False):
        cols = ["model", "rmse", "r2_oos", "hit_rate", "ic", "dm_pvalue", "strat_sharpe", "strat_ann_return",
                "strat_max_drawdown", "bh_sharpe"]
        cols = [c for c in cols if c in g.columns]
        lines += [f"### {tk}", "", _fmt(g[cols].set_index("model").sort_values("ic", ascending=False),
                                         pct_cols=("hit_rate", "strat_ann_return", "strat_max_drawdown"), dec=4), ""]
    lines += ["![equity](equity_curves.png)", ""]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
