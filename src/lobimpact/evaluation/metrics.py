from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_report(y_true: np.ndarray, y_pred: np.ndarray, target_names: list[str]) -> pd.DataFrame:
    rows = []
    for idx, target in enumerate(target_names):
        rows.append(
            {
                "target": target,
                "mae": mean_absolute_error(y_true[:, idx], y_pred[:, idx]),
                "rmse": np.sqrt(mean_squared_error(y_true[:, idx], y_pred[:, idx])),
                "r2": r2_score(y_true[:, idx], y_pred[:, idx]),
                "q90_abs_error": float(np.quantile(np.abs(y_true[:, idx] - y_pred[:, idx]), 0.9)),
            }
        )
    return pd.DataFrame(rows)


def segmented_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metadata: pd.DataFrame,
    target_names: list[str],
) -> pd.DataFrame:
    state = pd.Series(np.where(metadata["spread"] > metadata["spread"].median(), "wide_spread", "tight_spread"))
    depth_state = pd.Series(
        np.where(metadata["depth_imbalance"].abs() > metadata["depth_imbalance"].abs().median(), "imbalanced", "balanced")
    )
    segments = {
        "wide_spread": state == "wide_spread",
        "tight_spread": state == "tight_spread",
        "imbalanced": depth_state == "imbalanced",
        "balanced": depth_state == "balanced",
    }
    rows = []
    for name, mask in segments.items():
        if mask.sum() == 0:
            continue
        report = regression_report(y_true[mask.to_numpy()], y_pred[mask.to_numpy()], target_names)
        rows.append(
            {
                "segment": name,
                "avg_mae": float(report["mae"].mean()),
                "avg_rmse": float(report["rmse"].mean()),
                "avg_r2": float(report["r2"].mean()),
            }
        )
    return pd.DataFrame(rows)
