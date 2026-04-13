from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class FeatureBatch:
    tabular: np.ndarray
    sequence: np.ndarray
    targets: np.ndarray
    metadata: pd.DataFrame
    target_names: list[str]
    feature_names: list[str]


@dataclass
class PredictionBundle:
    predictions: np.ndarray
    target_names: list[str]
    metadata: pd.DataFrame
