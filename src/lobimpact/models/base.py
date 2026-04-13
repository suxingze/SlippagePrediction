from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class ImpactModel(ABC):
    @abstractmethod
    def fit(self, x_tabular: np.ndarray, x_sequence: np.ndarray, y: np.ndarray) -> None:
        raise NotImplementedError

    @abstractmethod
    def predict(self, x_tabular: np.ndarray, x_sequence: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict_cost_curve(self, x_tabular: np.ndarray, x_sequence: np.ndarray) -> np.ndarray:
        return self.predict(x_tabular, x_sequence)
