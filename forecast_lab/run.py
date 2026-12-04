"""Điểm chạy chính.

Ví dụ:
    # Chạy thử không cần mạng (dữ liệu mô phỏng)
    python run.py --tickers SYN_A SYN_B --models fast

    # Vàng + cổ phiếu Mỹ, dự báo 5 ngày, so sánh mọi mô hình mặc định
    python run.py --tickers GC=F GLD AAPL MSFT NVDA --horizon 5 --models default

    # Cổ phiếu Việt Nam (cần pip install vnstock)
    python run.py --watchlist vn --horizon 10

    # Giá vàng SJC tự nhập (CSV: date,close) + quan điểm chủ quan: kỳ vọng +2% trong 20 ngày, tin 30%
    python run.py --tickers data/manual/sjc_gold.csv --horizon 20 --view data/manual/sjc_gold.csv:+2:0.3

    # Chỉ so sánh mô hình, không tạo gợi ý
    python run.py --watchlist gold --no-signals
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from forecast_lab import models as M  # noqa: E402
from forecast_lab.backtest import WalkForwardConfig, walk_forward  # noqa: E402
from forecast_lab.data.loaders import load_prices  # noqa: E402
from forecast_lab.features import make_dataset  # noqa: E402
from forecast_lab.metrics import evaluate, leaderboard  # noqa: E402
from forecast_lab.report import equity_chart, write_report  # noqa: E402
from forecast_lab.signals import DISCLAIMER, parse_views, rank, signal_for_ticker  # noqa: E402

WATCHLISTS = {
    "gold": ["GC=F", "GLD", "IAU", "GDX"],  # vàng futures, ETF vàng, ETF mỏ vàng
    "us": ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META"],
    "vn": ["FPT.VN", "VCB.VN", "HPG.VN", "MWG.VN", "VNM.VN", "TCB.VN", "SSI.VN"],
    "demo": ["SYN_A", "SYN_B", "SYN_C"],
}
# tài sản liên quan dùng làm feature ngoại sinh
EXOG = {"gold": {"dxy": "DX-Y.NYB", "us10y": "^TNX", "vix": "^VIX"}, "us": {"spx": "^GSPC", "vix": "^VIX"}}


def main(argv=None):
    p = argparse.ArgumentParser(description="Phòng thí nghiệm dự báo giá cổ phiếu/vàng")
    p.add_argument("--tickers", nargs="*", default=[])
    p.add_argument("--watchlist", choices=sorted(WATCHLISTS), help="danh sách mã có sẵn")
    p.add_argument("--models", nargs="*", default=["default"], help=f"nhóm {list(M.GROUPS)} hoặc tên: {list(M.REGISTRY)}")
    p.add_argument("--horizon", type=int, default=5, help="số phiên dự báo phía trước")
    p.add_argument("--start", default="2012-01-01")
    p.add_argument("--min-train", type=int, default=756)
    p.add_argument("--step", type=int, default=63, help="huấn luyện lại sau mỗi bao nhiêu phiên")
    p.add_argument("--max-train", type=int, default=None, help="cửa sổ trượt (mặc định: mở rộng)")
    p.add_argument("--cost-bps", type=float, default=10.0, help="phí giao dịch mỗi lần đổi vị thế (bps)")
    p.add_argument("--exog", choices=["none", "gold", "us"], default="none", help="thêm feature tài sản liên quan")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--view", nargs="*", help="quan điểm chủ quan 'MÃ:%%kỳ_vọng:tin_cậy', vd GC=F:+3:0.4")
    p.add_argument("--no-signals", action="store_true")
    p.add_argument("--refresh", action="store_true", help="bỏ cache, tải lại dữ liệu")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    warnings.filterwarnings("ignore")  # ẩn cảnh báo hội tụ của sklearn/statsmodels

    tickers = list(a.tickers) + (WATCHLISTS[a.watchlist] if a.watchlist else [])
    if not tickers:
        p.error("cần --tickers hoặc --watchlist")
    names = M.resolve(a.models)
    if "naive_zero" not in names:
        names = ["naive_zero"] + names  # luôn có mốc so sánh
    cfg = WalkForwardConfig(min_train=a.min_train, step=a.step, max_train=a.max_train)
    out = Path(a.out or ROOT / "outputs" / time.strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    print(DISCLAIMER, "\n")
    print(f"Mô hình: {names}\nHorizon: {a.horizon} phiên | Kết quả: {out}\n")

    exog = {}
    if a.exog != "none":
        for k, t in EXOG[a.exog].items():
            try:
                exog[k] = load_prices(t, start=a.start, refresh=a.refresh)
            except Exception as e:
                print(f"[bỏ qua exog] {t}: {e}")

    datasets, all_preds = {}, []
    for tk in tickers:
        try:
            px = load_prices(tk, start=a.start, refresh=a.refresh)
        except Exception as e:
            print(f"[lỗi dữ liệu] {tk}: {e}")
            continue
        ds = make_dataset(Path(tk).stem if tk.lower().endswith(".csv") else tk, px, a.horizon, exog=exog)
        print(f"{ds.ticker}: {len(px)} phiên ({px.index[0].date()} → {px.index[-1].date()}), {ds.X.shape[1]} features")
        datasets[ds.ticker] = ds
        all_preds.append(walk_forward(ds, names, cfg))
    if not all_preds:
        sys.exit("Không có dữ liệu nào chạy được.")

    preds = pd.concat(all_preds, ignore_index=True)
    table = evaluate(preds, a.horizon, cost_bps=a.cost_bps)
    lb = leaderboard(table)
    preds.to_csv(out / "oos_predictions.csv", index=False)
    table.to_csv(out / "model_comparison.csv", index=False)
    lb.to_csv(out / "leaderboard.csv")
    equity_chart(preds, out / "equity_curves.png")

    pd.set_option("display.width", 200)
    print("\n=== BẢNG XẾP HẠNG MÔ HÌNH (trung bình các mã, sắp theo IC) ===")
    print(lb.round(4).to_string())

    sig = None
    if not a.no_signals:
        views = parse_views(a.view)
        sig = rank([signal_for_ticker(ds, table, top_k=a.top_k, view=views.get(tk)) for tk, ds in datasets.items()])
        sig.to_csv(out / "signals.csv")
        print("\n=== GỢI Ý (xếp theo score = lợi suất kỳ vọng / rủi ro) ===")
        print(sig[["ticker", "close", "action", "exp_return_pct", "vol_pct", "score", "prob_up", "models"]].round(3).to_string())
        print("\n" + DISCLAIMER)

    write_report(out, table, lb, sig, " ".join(sys.argv[1:] if argv is None else argv))
    print(f"\nĐã lưu: {out}/report.md, model_comparison.csv, leaderboard.csv, signals.csv, equity_curves.png")


if __name__ == "__main__":
    main()
