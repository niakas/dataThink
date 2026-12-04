"""Walk-forward backtest. Lý thuyết: docs/10_backtest_va_metrics.md

    |------ train (mở rộng dần) ------|purge h|-- test (step ngày) --|
    |----------- train ------------------------|purge h|-- test --|
    ...

- Mỗi "fold": huấn luyện trên quá khứ, dự báo `step` ngày tiếp theo, rồi trượt cửa sổ.
- Purge: bỏ h dòng train cuối vì nhãn của chúng (lợi suất h ngày tới) chồng lấn giai đoạn test.
- Kết quả: dự báo ngoài mẫu (out-of-sample) cho mọi ngày test -> tính metrics.
"""
from __future__ import annotations

import time
import traceback
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import models as M
from .features import Dataset


@dataclass
class WalkForwardConfig:
    min_train: int = 756  # ~3 năm giao dịch
    step: int = 63  # huấn luyện lại mỗi ~1 quý
    max_train: int | None = None  # None = cửa sổ mở rộng; số = cửa sổ trượt
    test_start: str | None = None  # tuỳ chọn: ngày bắt đầu test


def folds(ds: Dataset, cfg: WalkForwardConfig):
    n_lab = int(ds.labeled_mask().sum())  # các dòng có nhãn nằm liền ở đầu
    start = cfg.min_train
    if cfg.test_start:
        start = max(start, int(ds.X.index.searchsorted(pd.Timestamp(cfg.test_start))))
    for s in range(start, n_lab, cfg.step):
        as_of = s - 1
        hi = as_of - ds.horizon  # purge
        lo = 0 if cfg.max_train is None else max(0, hi + 1 - cfg.max_train)
        train_idx = np.arange(lo, hi + 1)
        test_idx = np.arange(s, min(s + cfg.step, n_lab))
        yield train_idx, as_of, test_idx


def walk_forward(ds: Dataset, model_names: list[str], cfg: WalkForwardConfig, verbose: bool = True) -> pd.DataFrame:
    """Trả về bảng dự báo OOS: date, ticker, model, pred, actual."""
    rows = []
    fl = list(folds(ds, cfg))
    if not fl:
        raise ValueError(f"{ds.ticker}: không đủ dữ liệu ({ds.n} dòng) cho min_train={cfg.min_train}")
    for name in model_names:
        t0 = time.time()
        preds, idxs = [], []
        try:
            for train_idx, as_of, test_idx in fl:
                m = M.create(name).fit(ds, train_idx, as_of)
                preds.append(np.asarray(m.predict(ds, test_idx), dtype=float))
                idxs.append(test_idx)
        except Exception as e:  # một mô hình lỗi không làm hỏng cả cuộc chạy
            print(f"  [lỗi] {ds.ticker}/{name}: {e}")
            if verbose:
                traceback.print_exc(limit=2)
            continue
        idx = np.concatenate(idxs)
        rows.append(pd.DataFrame({
            "date": ds.X.index[idx], "ticker": ds.ticker, "model": name,
            "pred": np.concatenate(preds), "actual": ds.y.to_numpy()[idx],
            "next_ret": ds.r.shift(-1).to_numpy()[idx],  # lợi suất ngày kế tiếp (cho mô phỏng giao dịch)
        }))
        if verbose:
            print(f"  {ds.ticker:>10} {name:<15} {len(fl):>3} folds  {time.time() - t0:6.1f}s")
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
