from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class SyntheticConfig:
    start_price: float = 100.0
    tick_size: float = 0.01
    levels: int = 5
    seed: int = 7


@dataclass
class DatasetConfig:
    data_path: str | None
    source_type: str
    file_format: str
    lobster_message_path: str | None
    lobster_orderbook_path: str | None
    lobster_price_scale: float
    book_depth: int
    sequence_length: int
    horizons: list[int]
    order_sizes: list[float]
    train_ratio: float
    val_ratio: float
    test_ratio: float
    target_reference_price: str
    n_events: int
    synthetic: SyntheticConfig


@dataclass
class FeatureConfig:
    use_sequence: bool = True
    normalize_by_day: bool = False


@dataclass
class ModelConfig:
    model_type: str
    hidden_dim: int
    num_layers: int
    dropout: float
    learning_rate: float
    batch_size: int
    epochs: int
    loss: str
    early_stopping_patience: int


@dataclass
class SimulationConfig:
    policy_horizon_index: int
    split_threshold_quantile: float
    defer_threshold_quantile: float
    defer_step: int


@dataclass
class ExperimentConfig:
    seed: int
    dataset: DatasetConfig
    features: FeatureConfig
    model: ModelConfig
    simulation: SimulationConfig


def _coerce_dataset(data: dict[str, Any]) -> DatasetConfig:
    synthetic = SyntheticConfig(**data["synthetic"])
    return DatasetConfig(
        data_path=data.get("data_path"),
        source_type=str(data.get("source_type", "synthetic")),
        file_format=str(data.get("file_format", "csv")),
        lobster_message_path=data.get("lobster_message_path"),
        lobster_orderbook_path=data.get("lobster_orderbook_path"),
        lobster_price_scale=float(data.get("lobster_price_scale", 10000.0)),
        book_depth=int(data["book_depth"]),
        sequence_length=int(data["sequence_length"]),
        horizons=[int(x) for x in data["horizons"]],
        order_sizes=[float(x) for x in data["order_sizes"]],
        train_ratio=float(data["train_ratio"]),
        val_ratio=float(data["val_ratio"]),
        test_ratio=float(data["test_ratio"]),
        target_reference_price=str(data["target_reference_price"]),
        n_events=int(data["n_events"]),
        synthetic=synthetic,
    )


def load_config(path: str | Path) -> ExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return ExperimentConfig(
        seed=int(raw["seed"]),
        dataset=_coerce_dataset(raw["dataset"]),
        features=FeatureConfig(**raw["features"]),
        model=ModelConfig(**raw["model"]),
        simulation=SimulationConfig(**raw["simulation"]),
    )
