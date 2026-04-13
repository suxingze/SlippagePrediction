from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ExecutionSimulator:
    target_names: list[str]
    policy_horizon_index: int = 0
    split_threshold_quantile: float = 0.65
    defer_threshold_quantile: float = 0.85
    defer_step: int = 3

    def _select_target_index(self) -> int:
        impact_columns = [idx for idx, name in enumerate(self.target_names) if name.startswith("impact_")]
        if not impact_columns:
            raise ValueError("No impact targets available for simulation.")
        return impact_columns[min(self.policy_horizon_index, len(impact_columns) - 1)]

    def simulate(self, predictions: np.ndarray, truth: np.ndarray, metadata: pd.DataFrame) -> pd.DataFrame:
        idx = self._select_target_index()
        predicted_impact = predictions[:, idx]
        true_impact = truth[:, idx]
        immediate_cost = np.maximum(true_impact, 0.0)

        split_threshold = float(np.quantile(predicted_impact, self.split_threshold_quantile))
        defer_threshold = float(np.quantile(predicted_impact, self.defer_threshold_quantile))

        realized_cost = []
        actions = []
        for i, pred in enumerate(predicted_impact):
            if pred >= defer_threshold and i + self.defer_step < len(true_impact):
                cost = max(true_impact[i + self.defer_step], 0.0)
                actions.append("defer")
            elif pred >= split_threshold and i + 1 < len(true_impact):
                cost = 0.5 * max(true_impact[i], 0.0) + 0.5 * max(true_impact[i + 1], 0.0)
                actions.append("split")
            else:
                cost = max(true_impact[i], 0.0)
                actions.append("immediate")
            realized_cost.append(cost)

        return pd.DataFrame(
            {
                "predicted_impact": predicted_impact,
                "true_impact": true_impact,
                "baseline_cost": immediate_cost,
                "policy_cost": realized_cost,
                "action": actions,
                "spread": metadata["spread"].to_numpy(),
            }
        )

    def summarize(self, simulation_df: pd.DataFrame, model_name: str) -> pd.DataFrame:
        baseline = simulation_df["baseline_cost"].to_numpy()
        policy = simulation_df["policy_cost"].to_numpy()
        reduction = 100.0 * (baseline.mean() - policy.mean()) / max(baseline.mean(), 1e-9)
        return pd.DataFrame(
            [
                {
                    "simulation_model": model_name,
                    "baseline_mean_cost": float(np.mean(baseline)),
                    "policy_mean_cost": float(np.mean(policy)),
                    "baseline_p95": float(np.quantile(baseline, 0.95)),
                    "policy_p95": float(np.quantile(policy, 0.95)),
                    "baseline_variance": float(np.var(baseline)),
                    "policy_variance": float(np.var(policy)),
                    "cost_reduction_pct": float(reduction),
                }
            ]
        )
