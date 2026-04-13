from __future__ import annotations

from pathlib import Path

import numpy as np

from lobimpact.config import load_config
from lobimpact.data.dataset import build_dataset, time_series_split
from lobimpact.models.baselines import MultiTargetTabularModel
from lobimpact.models.deep import LSTMImpactModel, TrainConfig
from lobimpact.pipeline import run_experiment


def test_models_fit_and_predict_shapes() -> None:
    config = load_config("configs/default.yaml")
    config.dataset.n_events = 180
    config.model.epochs = 2
    dataset = build_dataset(config.dataset)
    split = time_series_split(len(dataset.targets), 0.6, 0.2, 0.2)
    train_idx = split["train"]
    test_idx = split["test"]
    val_idx = split["val"]

    ridge = MultiTargetTabularModel(base_model="ridge")
    ridge.fit(dataset.tabular[train_idx], dataset.sequence[train_idx], dataset.targets[train_idx])
    ridge_pred = ridge.predict(dataset.tabular[test_idx], dataset.sequence[test_idx])
    assert ridge_pred.shape == dataset.targets[test_idx].shape

    deep = LSTMImpactModel(
        input_dim=dataset.sequence.shape[-1],
        output_dim=dataset.targets.shape[-1],
        config=TrainConfig(
            hidden_dim=32,
            num_layers=1,
            dropout=0.0,
            learning_rate=1e-3,
            batch_size=32,
            epochs=2,
            loss="huber",
            early_stopping_patience=2,
        ),
    )
    deep.fit(
        dataset.tabular[train_idx],
        dataset.sequence[train_idx],
        dataset.targets[train_idx],
        dataset.sequence[val_idx],
        dataset.targets[val_idx],
    )
    deep_pred = deep.predict(dataset.tabular[test_idx], dataset.sequence[test_idx])
    assert deep_pred.shape == dataset.targets[test_idx].shape
    assert np.isfinite(deep_pred).all()


def test_end_to_end_pipeline_writes_outputs() -> None:
    config = load_config("configs/default.yaml")
    config.dataset.n_events = 220
    config.model.epochs = 2
    out_dir = Path("test_outputs") / "run_default_case"
    reports = run_experiment(config, out_dir)
    assert "deep_metrics" in reports
    assert (out_dir / "deep_metrics.csv").exists()
    assert (out_dir / "simulation_summary.csv").exists()
    assert "simulation_model" in reports["simulation_summary"].columns


def test_real_event_stream_config_runs() -> None:
    config = load_config("configs/real_data.yaml")
    config.model.epochs = 2
    config.dataset.sequence_length = 10
    config.dataset.horizons = [2, 5]
    config.dataset.order_sizes = [10.0, 20.0]
    dataset = build_dataset(config.dataset)
    assert dataset.tabular.shape[0] > 0
    assert dataset.sequence.shape[1] == 10
    assert len(dataset.target_names) == 8


def test_lobster_sample_config_runs() -> None:
    config = load_config("configs/lobster_sample.yaml")
    dataset = build_dataset(config.dataset)
    assert dataset.tabular.shape[0] > 0
    assert dataset.sequence.shape[1] == config.dataset.sequence_length
    assert dataset.metadata["spread"].ge(0.0).all()
    assert len(dataset.target_names) == 2 * len(config.dataset.horizons) * len(config.dataset.order_sizes)
