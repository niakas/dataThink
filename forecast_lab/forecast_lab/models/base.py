"""Giao diện chung cho mọi mô hình.

Mọi mô hình dự báo cùng một đại lượng: lợi suất log h ngày tới (ds.y).
Nhờ vậy có thể so sánh công bằng: naive, thống kê, ML, deep learning.

    model.fit(ds, train_idx, as_of)
        train_idx : các dòng có nhãn ĐÃ BIẾT tại thời điểm as_of (đã purge h dòng cuối)
        as_of     : chỉ số dòng "hôm nay" khi huấn luyện; mô hình chuỗi thời gian
                    (ARIMA, GARCH) được dùng lợi suất ds.r[:as_of+1]
    model.predict(ds, idx) -> np.ndarray
        dự báo cho các dòng idx; tại dòng i chỉ được dùng thông tin đến ngày i
"""
from __future__ import annotations

import numpy as np

from ..features import Dataset


class BaseModel:
    name: str = "base"
    family: str = "base"  # naive | statistical | ml | deep
    doc: str = ""  # đường dẫn file lý thuyết trong docs/

    def fit(self, ds: Dataset, train_idx: np.ndarray, as_of: int) -> "BaseModel":
        raise NotImplementedError

    def predict(self, ds: Dataset, idx: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} {self.name}>"


class TabularModel(BaseModel):
    """Mô hình học trên bảng feature X -> y (Ridge, LightGBM, MLP...).

    Lớp con chỉ cần cài đặt make_estimator(). Target được chuẩn hoá theo độ lệch chuẩn
    để thuật toán ổn định, rồi nhân ngược lại khi dự báo.
    """

    family = "ml"

    def make_estimator(self):
        raise NotImplementedError

    def fit(self, ds, train_idx, as_of):
        X = ds.X.to_numpy()[train_idx]
        y = ds.y.to_numpy()[train_idx]
        self._scale = float(np.std(y)) or 1.0
        self.est_ = self.make_estimator()
        self.est_.fit(X, y / self._scale)
        return self

    def predict(self, ds, idx):
        return self.est_.predict(ds.X.to_numpy()[idx]) * self._scale
