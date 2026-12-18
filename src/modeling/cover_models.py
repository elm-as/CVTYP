"""LightGBM cover-type classifier and a 1-nearest-neighbour probe on standardised terrain columns."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.core.cvtyp_config import CONTINUOUS, ModelConfig


def fit_predict(train: tuple[pd.DataFrame, pd.Series], test_features: pd.DataFrame, settings: ModelConfig) -> np.ndarray:
    """Fit LightGBM on (features, cover type) and predict the test cells."""
    model = lgb.LGBMClassifier(n_estimators=settings.n_estimators, learning_rate=settings.learning_rate,
                               num_leaves=settings.num_leaves, random_state=settings.random_state, verbose=-1, n_jobs=4)
    model.fit(*train)
    return model.predict(test_features)


def nearest_neighbour_predict(train: tuple[pd.DataFrame, pd.Series], test_features: pd.DataFrame) -> np.ndarray:
    """Copy the cover type of the most similar training cell (terrain columns only)."""
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1, n_jobs=4))
    model.fit(train[0][list(CONTINUOUS)], train[1])
    return model.predict(test_features[list(CONTINUOUS)])
