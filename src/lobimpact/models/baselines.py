from __future__ import annotations

import numpy as np
try:
    from lightgbm import LGBMRegressor
except ModuleNotFoundError:  # pragma: no cover - environment dependent
    LGBMRegressor = None
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from lobimpact.models.base import ImpactModel


class MultiTargetTabularModel(ImpactModel):
    def __init__(self, base_model: str = "ridge") -> None:
        if base_model == "lightgbm":
            if LGBMRegressor is None:
                raise ImportError("lightgbm is not installed in the current environment.")
            self.pipeline = MultiOutputRegressor(
                LGBMRegressor(
                    n_estimators=120,
                    learning_rate=0.05,
                    num_leaves=31,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=7,
                    verbose=-1,
                )
            )
        elif base_model == "ridge":
            self.pipeline = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", Ridge(alpha=1.0)),
                ]
            )
        else:
            raise ValueError(f"Unsupported baseline model: {base_model}")

    def fit(self, x_tabular: np.ndarray, x_sequence: np.ndarray, y: np.ndarray) -> None:
        self.pipeline.fit(x_tabular, y)

    def predict(self, x_tabular: np.ndarray, x_sequence: np.ndarray) -> np.ndarray:
        pred = self.pipeline.predict(x_tabular)
        return np.asarray(pred, dtype=np.float32)
