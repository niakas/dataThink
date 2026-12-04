"""Mô hình học máy trên bảng feature.

Ridge/Lasso      : docs/models/04_linear_regularized.md
Random Forest    : docs/models/05_tree_ensembles.md
LightGBM/XGBoost : docs/models/05_tree_ensembles.md
MLP              : docs/models/06_neural_networks.md
"""
from __future__ import annotations

import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit

from .base import TabularModel


class RidgeModel(TabularModel):
    name, doc = "ridge", "docs/models/04_linear_regularized.md"

    def make_estimator(self):
        return make_pipeline(StandardScaler(), RidgeCV(alphas=[1, 10, 100, 1000, 10000]))


class LassoModel(TabularModel):
    name, doc = "lasso", "docs/models/04_linear_regularized.md"

    def make_estimator(self):
        return make_pipeline(StandardScaler(), LassoCV(alphas=np.logspace(-4, 0, 25), cv=TimeSeriesSplit(4), max_iter=5000))


class RandomForestModel(TabularModel):
    name, doc = "random_forest", "docs/models/05_tree_ensembles.md"

    def make_estimator(self):
        return RandomForestRegressor(n_estimators=200, max_depth=5, min_samples_leaf=50, max_features=0.5, n_jobs=-1, random_state=0)


class LightGBMModel(TabularModel):
    name, doc = "lightgbm", "docs/models/05_tree_ensembles.md"

    def make_estimator(self):
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=300, learning_rate=0.02, num_leaves=15, max_depth=4, min_child_samples=80,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1, random_state=0,
        )


class XGBoostModel(TabularModel):
    name, doc = "xgboost", "docs/models/05_tree_ensembles.md"

    def make_estimator(self):
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=300, learning_rate=0.02, max_depth=3, min_child_weight=20, subsample=0.8,
            colsample_bytree=0.7, reg_lambda=5.0, n_jobs=4, random_state=0,
        )


class MLPModel(TabularModel):
    name, family, doc = "mlp", "deep", "docs/models/06_neural_networks.md"

    def make_estimator(self):
        return make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-2, learning_rate_init=1e-3, max_iter=300,
                         early_stopping=True, validation_fraction=0.15, n_iter_no_change=15, random_state=0),
        )
