"""Mô hình thống kê chuỗi thời gian.

ARIMA  : docs/models/02_arima.md
GARCH  : docs/models/03_garch.md
Prophet: docs/models/08_prophet.md
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .base import BaseModel


class ARIMAModel(BaseModel):
    """ARMA(p,q) trên lợi suất ngày (tương đương ARIMA(p,1,q) trên log giá).

    Cài đặt hiệu quả cho walk-forward: ước lượng tham số 1 lần trên dữ liệu train,
    sau đó chạy bộ lọc Kalman với tham số CỐ ĐỊNH trên toàn chuỗi. Trạng thái dự báo
    a_{t+1|t} chỉ dùng dữ liệu đến t, nên dự báo h bước từ mọi điểm gốc không bị nhìn trước.
        ŷ_{t+k|t} = Z · T^{k-1} · a_{t+1|t},   tổng k = 1..h  -> lợi suất h ngày.
    """

    name, family, doc = "arima", "statistical", "docs/models/02_arima.md"

    def __init__(self, order=(1, 0, 1), lookback: int = 1500):
        self.order, self.lookback = order, lookback

    def fit(self, ds, train_idx, as_of):
        from statsmodels.tsa.arima.model import ARIMA

        r = ds.r.to_numpy()
        lo = max(1, as_of + 1 - self.lookback)
        self.mu_ = float(np.mean(r[lo : as_of + 1]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res_ = ARIMA(r[lo : as_of + 1] - self.mu_, order=self.order, trend="n").fit()
        return self

    def predict(self, ds, idx):
        from statsmodels.tsa.arima.model import ARIMA

        h = ds.horizon
        r = ds.r.to_numpy()
        end = int(np.max(idx)) + 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            full = ARIMA(r[1:end] - self.mu_, order=self.order, trend="n").filter(self.res_.params)
        fr = full.filter_results
        Z = fr.design[:, :, 0]
        T = fr.transition[:, :, 0]
        M, Tk = np.zeros_like(Z), np.eye(T.shape[0])
        for _ in range(h):
            M += Z @ Tk
            Tk = Tk @ T
        # predicted_state[:, j] = a_{j|j-1} theo chỉ số của chuỗi r[1:end]; gốc i -> cột i
        states = fr.predicted_state[:, np.asarray(idx)]
        return (M @ states).ravel() + self.mu_ * h


class GARCHModel(BaseModel):
    """AR(1)-GARCH(1,1) với phân phối Student-t (thư viện `arch`).

    Ngoài kỳ vọng lợi suất, mô hình còn dự báo ĐỘ BIẾN ĐỘNG (rủi ro), được dùng
    để chuẩn hoá tín hiệu mua/bán (lợi suất kỳ vọng / rủi ro).
    """

    name, family, doc = "garch", "statistical", "docs/models/03_garch.md"

    def __init__(self, lookback: int = 2000):
        self.lookback = lookback

    def fit(self, ds, train_idx, as_of):
        self.as_of_ = as_of
        self.lo_ = max(1, as_of + 1 - self.lookback)
        return self  # việc ước lượng gắn với chuỗi đầy đủ, làm trong predict

    def _run(self, ds, idx):
        from arch import arch_model

        r = ds.r.to_numpy()
        end = int(np.max(idx)) + 1
        y = pd.Series(r[self.lo_ : end] * 100)
        am = arch_model(y, mean="AR", lags=1, vol="GARCH", p=1, q=1, dist="t", rescale=False)
        res = am.fit(last_obs=self.as_of_ + 1 - self.lo_, disp="off", show_warning=False)
        start = int(np.min(idx)) - self.lo_
        f = res.forecast(horizon=ds.horizon, start=start, reindex=False)
        pos = np.asarray(idx) - self.lo_ - start
        mean = f.mean.to_numpy()[pos].sum(axis=1) / 100
        vol = np.sqrt(f.variance.to_numpy()[pos].sum(axis=1)) / 100
        return mean, vol

    def predict(self, ds, idx):
        mean, self.last_vol_ = self._run(ds, idx)
        return mean

    def predict_vol(self, ds, idx):
        """Độ lệch chuẩn dự báo của lợi suất h ngày tới."""
        return self._run(ds, idx)[1]


class ProphetModel(BaseModel):
    """Prophet (Meta): log giá = xu hướng tuyến tính từng khúc + mùa vụ tuần/năm.

    Dự báo lợi suất h ngày = ŷ(t+h) − ŷ(t). Cần `pip install prophet`. Khá chậm.
    """

    name, family, doc = "prophet", "statistical", "docs/models/08_prophet.md"

    def __init__(self, lookback: int = 1000):
        self.lookback = lookback

    def fit(self, ds, train_idx, as_of):
        import logging

        for lg in ("cmdstanpy", "prophet", "prophet.plot"):
            logging.getLogger(lg).setLevel(logging.ERROR)
        from prophet import Prophet

        lo = max(0, as_of + 1 - self.lookback)
        df = pd.DataFrame({"ds": ds.X.index[lo : as_of + 1], "y": np.log(ds.prices["close"].to_numpy()[lo : as_of + 1])})
        self.m_ = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True, changepoint_prior_scale=0.05)
        self.m_.fit(df)
        return self

    def predict(self, ds, idx):
        idx = np.asarray(idx)
        dates = ds.X.index
        last = dates[-1]
        extra = pd.bdate_range(last + pd.offsets.BDay(1), periods=ds.horizon)
        all_dates = dates.append(extra)
        need = np.unique(np.concatenate([idx, idx + ds.horizon]))
        fc = self.m_.predict(pd.DataFrame({"ds": all_dates[need]})).set_index("ds")["yhat"]
        return fc.loc[all_dates[idx + ds.horizon]].to_numpy() - fc.loc[all_dates[idx]].to_numpy()
