from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from lobimpact.config import ExperimentConfig
from lobimpact.data.dataset import build_dataset, time_series_split
from lobimpact.evaluation.metrics import regression_report, segmented_report
from lobimpact.evaluation.simulation import ExecutionSimulator
from lobimpact.models.baselines import MultiTargetTabularModel
from lobimpact.models.deep import LSTMImpactModel, TrainConfig


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _select_best_model(metric_frames: dict[str, pd.DataFrame]) -> str:
    scored = []
    for model_name, frame in metric_frames.items():
        if "mae" not in frame.columns:
            continue
        series = pd.to_numeric(frame["mae"], errors="coerce").dropna()
        if len(series) == 0:
            continue
        scored.append((model_name, float(series.mean())))
    if not scored:
        raise ValueError("No model metrics available for simulation model selection.")
    scored.sort(key=lambda item: item[1])
    return scored[0][0]


def run_experiment(config: ExperimentConfig, output_dir: str | Path) -> dict[str, pd.DataFrame]:
    out_dir = Path(output_dir)
    _ensure_dir(out_dir)
    np.random.seed(config.seed)

    dataset = build_dataset(config.dataset)
    split = time_series_split(
        len(dataset.targets),
        config.dataset.train_ratio,
        config.dataset.val_ratio,
        config.dataset.test_ratio,
    )

    train_idx = split["train"]
    val_idx = split["val"]
    test_idx = split["test"]

    x_train_tab, y_train = dataset.tabular[train_idx], dataset.targets[train_idx]
    x_val_tab, y_val = dataset.tabular[val_idx], dataset.targets[val_idx]
    x_test_tab, y_test = dataset.tabular[test_idx], dataset.targets[test_idx]
    x_train_seq = dataset.sequence[train_idx]
    x_val_seq = dataset.sequence[val_idx]
    x_test_seq = dataset.sequence[test_idx]

    ridge = MultiTargetTabularModel(base_model="ridge")
    ridge.fit(x_train_tab, x_train_seq, y_train)
    ridge_pred = ridge.predict(x_test_tab, x_test_seq)
    model_predictions: dict[str, np.ndarray] = {"ridge": ridge_pred}

    deep = LSTMImpactModel(
        input_dim=x_train_seq.shape[-1],
        output_dim=y_train.shape[-1],
        config=TrainConfig(
            hidden_dim=config.model.hidden_dim,
            num_layers=config.model.num_layers,
            dropout=config.model.dropout,
            learning_rate=config.model.learning_rate,
            batch_size=config.model.batch_size,
            epochs=config.model.epochs,
            loss=config.model.loss,
            early_stopping_patience=config.model.early_stopping_patience,
            seed=config.seed,
        ),
    )
    deep.fit(x_train_tab, x_train_seq, y_train, x_val_seq, y_val)
    deep_pred = deep.predict(x_test_tab, x_test_seq)
    model_predictions["deep"] = deep_pred

    reports = {
        "ridge_metrics": regression_report(y_test, ridge_pred, dataset.target_names),
        "deep_metrics": regression_report(y_test, deep_pred, dataset.target_names),
        "deep_segments": segmented_report(
            y_test,
            deep_pred,
            dataset.metadata.iloc[test_idx].reset_index(drop=True),
            dataset.target_names,
        ),
    }
    try:
        gbm = MultiTargetTabularModel(base_model="lightgbm")
        gbm.fit(x_train_tab, x_train_seq, y_train)
        gbm_pred = gbm.predict(x_test_tab, x_test_seq)
        model_predictions["lightgbm"] = gbm_pred
        reports["lightgbm_metrics"] = regression_report(y_test, gbm_pred, dataset.target_names)
    except ImportError:
        reports["lightgbm_metrics"] = pd.DataFrame(
            [{"target": "unavailable", "mae": np.nan, "rmse": np.nan, "r2": np.nan, "q90_abs_error": np.nan}]
        )

    metric_frames = {
        "ridge": reports["ridge_metrics"],
        "deep": reports["deep_metrics"],
        "lightgbm": reports["lightgbm_metrics"],
    }
    simulation_model = _select_best_model(metric_frames)

    simulator = ExecutionSimulator(
        target_names=dataset.target_names,
        policy_horizon_index=config.simulation.policy_horizon_index,
        split_threshold_quantile=config.simulation.split_threshold_quantile,
        defer_threshold_quantile=config.simulation.defer_threshold_quantile,
        defer_step=config.simulation.defer_step,
    )
    simulation = simulator.simulate(
        model_predictions[simulation_model],
        y_test,
        dataset.metadata.iloc[test_idx].reset_index(drop=True),
    )
    simulation["simulation_model"] = simulation_model
    reports["simulation_summary"] = simulator.summarize(simulation, simulation_model)
    reports["simulation_actions"] = simulation

    for name, frame in reports.items():
        frame.to_csv(out_dir / f"{name}.csv", index=False)

    summary = {
        "config": asdict(config),
        "n_samples": int(len(dataset.targets)),
        "target_count": int(len(dataset.target_names)),
        "feature_count": int(len(dataset.feature_names)),
        "simulation_model": simulation_model,
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return reports
