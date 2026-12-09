"""Tầng dữ liệu: tải giá từ nhiều nguồn về một định dạng chuẩn.

Định dạng chuẩn: DataFrame index = DatetimeIndex (ngày), cột
    open, high, low, close, volume   (close là bắt buộc, các cột khác tuỳ chọn)

Nguồn hỗ trợ:
    - yfinance  : cổ phiếu toàn cầu, ETF, vàng (GC=F futures, GLD ETF), chỉ số (^GSPC, ^VIX), tỷ giá (DX-Y.NYB)
    - vnstock   : cổ phiếu Việt Nam (FPT, VCB, HPG...), cần `pip install vnstock`
    - csv       : file tự nhập tay, ví dụ giá vàng SJC (cột date, close)
    - synthetic : dữ liệu mô phỏng để chạy thử khi không có mạng
"""
from __future__ import annotations

import os
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
STD_COLS = ["open", "high", "low", "close", "volume"]


def _standardize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):  # yfinance mới trả MultiIndex (field, ticker)
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    if "adj_close" in df.columns and "close" not in df.columns:
        df = df.rename(columns={"adj_close": "close"})
    for c in ("date", "time", "datetime"):
        if c in df.columns:
            df = df.set_index(c)
            break
    df.index = pd.to_datetime(df.index).tz_localize(None) if getattr(df.index, "tz", None) else pd.to_datetime(df.index)
    df.index.name = "date"
    keep = [c for c in STD_COLS if c in df.columns]
    if "close" not in keep:
        raise ValueError(f"Dữ liệu thiếu cột 'close'. Các cột hiện có: {list(df.columns)}")
    df = df[keep].apply(pd.to_numeric, errors="coerce")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["close"])
    df = df[df["close"] > 0]
    return df


# ----------------------------------------------------------------------------- nguồn

def load_yfinance(ticker: str, start: str = "2010-01-01", end: str | None = None) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError(f"yfinance không trả dữ liệu cho {ticker}")
    return _standardize(raw)


def load_vnstock(ticker: str, start: str = "2015-01-01", end: str | None = None, source: str = "VCI") -> pd.DataFrame:
    """Cổ phiếu Việt Nam qua thư viện vnstock (API của vnstock hay thay đổi giữa các phiên bản)."""
    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    try:  # vnstock >= 3.x
        from vnstock import Vnstock

        raw = Vnstock().stock(symbol=ticker, source=source).quote.history(start=start, end=end, interval="1D")
    except ImportError as e:
        raise ImportError("Chưa cài vnstock: pip install vnstock") from e
    except Exception:
        from vnstock import Quote  # một số bản mới dùng lớp Quote

        raw = Quote(symbol=ticker, source=source).history(start=start, end=end, interval="1D")
    return _standardize(raw)


def load_csv(path: str) -> pd.DataFrame:
    """CSV tự nhập: tối thiểu 2 cột `date,close` (có thể thêm open,high,low,volume)."""
    return _standardize(pd.read_csv(path))


def make_synthetic(ticker: str = "SYN", n: int = 2500, seed: int | None = None, start: str = "2015-01-01") -> pd.DataFrame:
    """Giá mô phỏng: 2 chế độ thị trường (tăng/giảm) + chút quán tính + biến động cụm kiểu GARCH.

    Chỉ dùng để kiểm thử pipeline. Mô hình 'thắng' trên dữ liệu này KHÔNG có nghĩa thắng trên thị trường thật.
    """
    rng = np.random.default_rng(seed if seed is not None else zlib.crc32(ticker.encode()))
    dates = pd.bdate_range(start=start, periods=n)
    regime, var, r_prev = 0, 1e-4, 0.0
    mu = (0.0006, -0.0004)
    out = np.empty(n)
    for t in range(n):
        if rng.random() < 0.01:
            regime = 1 - regime
        var = 2e-6 + 0.08 * r_prev**2 + 0.9 * var  # GARCH(1,1)
        r = mu[regime] + 0.05 * r_prev + np.sqrt(var) * rng.standard_t(5) / np.sqrt(5 / 3)
        out[t], r_prev = r, r
    close = 100 * np.exp(np.cumsum(out))
    noise = np.abs(rng.normal(0, 0.004, n))
    df = pd.DataFrame(
        {
            "open": close * np.exp(rng.normal(0, 0.002, n)),
            "high": close * np.exp(noise),
            "low": close * np.exp(-noise),
            "close": close,
            "volume": rng.lognormal(13, 0.3, n).round(),
        },
        index=pd.DatetimeIndex(dates, name="date"),
    )
    return df


# ----------------------------------------------------------------------------- điều phối

def guess_source(ticker: str) -> str:
    t = ticker.upper()
    if t.startswith("SYN"):
        return "synthetic"
    if t.endswith(".CSV") or os.path.sep in ticker or "/" in ticker:
        return "csv"
    if t.endswith(".VN"):
        return "vnstock"
    return "yfinance"


def load_prices(
    ticker: str,
    source: str | None = None,
    start: str = "2012-01-01",
    end: str | None = None,
    use_cache: bool = True,
    refresh: bool = False,
) -> pd.DataFrame:
    """Tải giá cho một mã. Kết quả được cache ở data/raw/<ticker>.csv.

    Quy ước mã:
        AAPL, MSFT, ^GSPC, GC=F (vàng futures), GLD  -> yfinance
        FPT.VN, VCB.VN, HPG.VN                        -> vnstock (bỏ đuôi .VN khi gọi)
        đường_dẫn/file.csv                            -> CSV tự nhập
        SYN_A, SYN_B ...                              -> dữ liệu mô phỏng
    """
    source = source or guess_source(ticker)
    if source == "synthetic":
        return make_synthetic(ticker)
    if source == "csv":
        return load_csv(ticker)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe = ticker.replace("^", "IDX_").replace("=", "_").replace("/", "_")
    cache = CACHE_DIR / f"{safe}.csv"
    if use_cache and cache.exists() and not refresh:
        df = load_csv(str(cache))
        if end is None and (pd.Timestamp.today() - df.index[-1]).days > 3:
            refresh = True  # cache cũ -> tải lại
        else:
            return df.loc[start:end] if end else df.loc[start:]

    if source == "vnstock":
        df = load_vnstock(ticker.upper().removesuffix(".VN"), start=start, end=end)
    elif source == "yfinance":
        df = load_yfinance(ticker, start=start, end=end)
    else:
        raise ValueError(f"Nguồn không hỗ trợ: {source}")
    if use_cache:
        df.to_csv(cache)
    return df
