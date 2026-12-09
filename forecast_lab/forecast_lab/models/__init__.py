"""Sổ đăng ký mô hình. Thêm mô hình mới: viết lớp kế thừa BaseModel rồi thêm vào REGISTRY."""
from __future__ import annotations

import importlib.util

from .base import BaseModel, TabularModel
from .ml import LassoModel, LightGBMModel, MLPModel, RandomForestModel, RidgeModel, XGBoostModel
from .naive import HistoricalMean, NaiveMomentum, ZeroReturn
from .statistical import ARIMAModel, GARCHModel, ProphetModel
from .deep import LSTMModel, TransformerModel

REGISTRY: dict[str, type[BaseModel]] = {
    m.name: m
    for m in [
        ZeroReturn, HistoricalMean, NaiveMomentum,
        ARIMAModel, GARCHModel, ProphetModel,
        RidgeModel, LassoModel, RandomForestModel, LightGBMModel, XGBoostModel,
        MLPModel, LSTMModel, TransformerModel,
    ]
}

_REQUIRES = {"prophet": "prophet", "lstm": "torch", "transformer": "torch", "xgboost": "xgboost", "lightgbm": "lightgbm"}

GROUPS = {
    "baseline": ["naive_zero", "naive_mean", "naive_momentum"],
    "fast": ["naive_zero", "naive_mean", "naive_momentum", "arima", "garch", "ridge", "lasso", "lightgbm", "xgboost"],
    "default": ["naive_zero", "naive_mean", "naive_momentum", "arima", "garch", "ridge", "lasso",
                "random_forest", "lightgbm", "xgboost", "mlp"],
    "deep": ["mlp", "lstm", "transformer"],
    "all": list(REGISTRY),
}


def available(name: str) -> bool:
    pkg = _REQUIRES.get(name)
    return pkg is None or importlib.util.find_spec(pkg) is not None


def resolve(names: list[str]) -> list[str]:
    """'default', 'all', 'fast'... hoặc danh sách tên. Bỏ qua (kèm cảnh báo) mô hình thiếu thư viện."""
    out: list[str] = []
    for n in names:
        for m in GROUPS.get(n, [n]):
            if m not in REGISTRY:
                raise KeyError(f"Không có mô hình '{m}'. Có: {sorted(REGISTRY)}")
            if not available(m):
                print(f"[bỏ qua] {m}: chưa cài thư viện '{_REQUIRES[m]}'")
                continue
            if m not in out:
                out.append(m)
    return out


def create(name: str) -> BaseModel:
    return REGISTRY[name]()
