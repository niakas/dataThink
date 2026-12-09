"""Pipeline dùng chung cho web API: giống run.py nhưng có callback tiến độ, hỗ trợ huỷ,
và lưu thêm dữ liệu giá + đường equity để frontend vẽ biểu đồ tương tác.

Không thay đổi run.py (CLI vẫn chạy như cũ).
"""
from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from forecast_lab import models as M
from forecast_lab.backtest import WalkForwardConfig, walk_forward
from forecast_lab.data.loaders import load_prices
from forecast_lab.features import make_dataset
from forecast_lab.metrics import evaluate, leaderboard, strategy_returns
from forecast_lab.report import equity_chart, write_report
from forecast_lab.signals import View, rank, signal_for_ticker

WATCHLISTS = {
    "gold": ["GC=F", "GLD", "IAU", "GDX"],
    "us": ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META"],
    "vn": ["FPT.VN", "VCB.VN", "HPG.VN", "MWG.VN", "VNM.VN", "TCB.VN", "SSI.VN"],
    "demo": ["SYN_A", "SYN_B", "SYN_C"],
}
EXOG = {"gold": {"dxy": "DX-Y.NYB", "us10y": "^TNX", "vix": "^VIX"}, "us": {"spx": "^GSPC", "vix": "^VIX"}}


class Cancelled(Exception):
    pass


@dataclass
class RunConfig:
    tickers: list[str] = field(default_factory=list)  # mã hoặc đường dẫn CSV đã upload
    labels: dict[str, str] = field(default_factory=dict)  # đường dẫn CSV -> tên hiển thị
    models: list[str] = field(default_factory=lambda: ["fast"])
    horizon: int = 5
    start: str = "2012-01-01"
    end: str | None = None
    min_train: int = 756
    step: int = 63
    max_train: int | None = None
    cost_bps: float = 10.0
    exog: str = "none"
    top_k: int = 3
    views: dict[str, dict] = field(default_factory=dict)  # tên mã -> {expected_pct, confidence}
    signals: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


ProgressFn = Callable[[float, str], None]


def _equity(preds: pd.DataFrame, cost_bps: float) -> dict:
    """{ticker: {model: [[date, value], ...], '__bh__': [...]}} — đường giá trị danh mục giả lập."""
    out: dict = {}
    for tk, g0 in preds.groupby("ticker", sort=False):
        d: dict = {}
        for mname, g in g0.groupby("model", sort=False):
            g = g.dropna(subset=["next_ret"])
            sr, _ = strategy_returns(g.pred.to_numpy(), g.next_ret.to_numpy(), cost_bps=cost_bps)
            d[mname] = np.exp(np.cumsum(sr)).round(5).tolist()
            d.setdefault("__dates__", g.date.dt.strftime("%Y-%m-%d").tolist())
        g = g0[g0.model == g0.model.iloc[0]].dropna(subset=["next_ret"])
        d["__bh__"] = np.exp(np.cumsum(g.next_ret.to_numpy())).round(5).tolist()
        out[tk] = d
    return out


def run_pipeline(cfg: RunConfig, out: Path, progress: ProgressFn, is_cancelled: Callable[[], bool]) -> dict:
    warnings.filterwarnings("ignore")
    out.mkdir(parents=True, exist_ok=True)

    def check():
        if is_cancelled():
            raise Cancelled()

    names = M.resolve(cfg.models)
    if "naive_zero" not in names:
        names = ["naive_zero"] + names
    wf = WalkForwardConfig(min_train=cfg.min_train, step=cfg.step, max_train=cfg.max_train)
    progress(0.01, f"Mô hình: {', '.join(names)}")

    exog = {}
    if cfg.exog != "none":
        for k, t in EXOG[cfg.exog].items():
            check()
            try:
                exog[k] = load_prices(t, start=cfg.start, end=cfg.end)
                progress(0.02, f"Đã tải feature ngoại sinh {t}")
            except Exception as e:
                progress(0.02, f"[bỏ qua exog] {t}: {e}")

    # 1) tải dữ liệu
    datasets, prices = {}, []
    for tk in cfg.tickers:
        check()
        label = cfg.labels.get(tk) or (Path(tk).stem if tk.lower().endswith(".csv") else tk)
        try:
            px = load_prices(tk, start=cfg.start, end=cfg.end)
            px = px.loc[cfg.start: cfg.end] if cfg.end else px.loc[cfg.start:]
            if len(px) < 300:
                raise ValueError(f"chỉ có {len(px)} phiên trong khoảng ngày đã chọn")
        except Exception as e:
            progress(0.05, f"[lỗi dữ liệu] {label}: {e}")
            continue
        ds = make_dataset(label, px, cfg.horizon, exog=exog)
        datasets[label] = ds
        prices.append(px.assign(ticker=label))
        progress(0.05, f"{label}: {len(px)} phiên ({px.index[0].date()} → {px.index[-1].date()}), {ds.X.shape[1]} features")
    if not datasets:
        raise RuntimeError("Không có dữ liệu nào chạy được (xem log).")

    # 2) walk-forward: từng (mã, mô hình) để báo tiến độ chi tiết
    total = len(datasets) * len(names)
    done, all_preds = 0, []
    for label, ds in datasets.items():
        for name in names:
            check()
            try:
                p = walk_forward(ds, [name], wf, verbose=False)
                if len(p):
                    all_preds.append(p)
                    progress(0.05 + 0.75 * (done + 1) / total, f"{label} / {name}: xong")
                else:
                    progress(0.05 + 0.75 * (done + 1) / total, f"{label} / {name}: lỗi (bỏ qua)")
            except ValueError as e:
                progress(0.05 + 0.75 * (done + 1) / total, f"{label} / {name}: {e}")
            done += 1
    if not all_preds:
        raise RuntimeError("Không mô hình nào chạy được. Thử giảm min_train/step hoặc mở rộng khoảng ngày.")

    # 3) đánh giá
    check()
    progress(0.82, "Tính chỉ số đánh giá")
    preds = pd.concat(all_preds, ignore_index=True)
    table = evaluate(preds, cfg.horizon, cost_bps=cfg.cost_bps)
    lb = leaderboard(table)
    preds.to_csv(out / "oos_predictions.csv", index=False)
    table.to_csv(out / "model_comparison.csv", index=False)
    lb.to_csv(out / "leaderboard.csv")
    pd.concat(prices).to_csv(out / "prices.csv")
    (out / "equity.json").write_text(json.dumps(_equity(preds, cfg.cost_bps)))
    try:
        equity_chart(preds, out / "equity_curves.png")
    except Exception as e:  # ảnh tĩnh chỉ để tải về, không bắt buộc
        progress(0.85, f"[bỏ qua ảnh equity] {e}")

    # 4) tín hiệu
    sig = None
    if cfg.signals:
        progress(0.88, "Huấn luyện lại top mô hình và tạo tín hiệu")
        views = {k: View(float(v["expected_pct"]), float(v.get("confidence", 0.3))) for k, v in cfg.views.items()}
        sigs = []
        for i, (label, ds) in enumerate(datasets.items()):
            check()
            if label not in set(table.ticker):
                continue
            sigs.append(signal_for_ticker(ds, table, top_k=cfg.top_k, view=views.get(label)))
            progress(0.88 + 0.1 * (i + 1) / len(datasets), f"Tín hiệu {label}: {sigs[-1]['action']}")
        if sigs:
            sig = rank(sigs)
            sig.to_csv(out / "signals.csv")

    write_report(out, table, lb, sig, json.dumps(cfg.to_dict(), ensure_ascii=False))
    progress(1.0, "Hoàn tất")
    return {"tickers": list(datasets), "models": names}
