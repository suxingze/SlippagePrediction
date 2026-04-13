from __future__ import annotations

import numpy as np

from lobimpact.config import DatasetConfig
from lobimpact.data.book import reconstruct_book
from lobimpact.data.io import (
    load_lobster_pair,
    load_table,
    normalize_book_snapshot,
    normalize_event_stream,
    normalize_lobster_sample,
)
from lobimpact.data.synthetic import generate_synthetic_lob_events
from lobimpact.features.engineering import build_feature_frame, make_sequence_tensor
from lobimpact.labels.targets import build_targets
from lobimpact.types import FeatureBatch


def _load_book_source(config: DatasetConfig):
    if config.source_type == "synthetic":
        events = generate_synthetic_lob_events(config.n_events, config.synthetic)
        return reconstruct_book(events, depth=config.book_depth)

    if config.source_type == "lobster":
        if not config.lobster_message_path or not config.lobster_orderbook_path:
            raise ValueError("LOBSTER source requires both lobster_message_path and lobster_orderbook_path.")
        message, orderbook = load_lobster_pair(config.lobster_message_path, config.lobster_orderbook_path)
        return normalize_lobster_sample(
            message=message,
            orderbook=orderbook,
            depth=config.book_depth,
            price_scale=config.lobster_price_scale,
        )

    if not config.data_path:
        raise ValueError("dataset.data_path is required for non-synthetic sources.")

    raw = load_table(config.data_path, config.file_format)
    if config.source_type == "event_stream":
        events = normalize_event_stream(raw)
        return reconstruct_book(events, depth=config.book_depth)
    if config.source_type == "book_snapshot":
        return normalize_book_snapshot(raw, depth=config.book_depth)
    raise ValueError(f"Unsupported dataset source_type: {config.source_type}")


def build_dataset(config: DatasetConfig) -> FeatureBatch:
    book = _load_book_source(config)
    if len(book) <= max(config.horizons):
        raise ValueError(
            f"Dataset has {len(book)} rows, which is not enough for max horizon {max(config.horizons)}."
        )
    feature_frame, feature_names = build_feature_frame(book, depth=config.book_depth)
    targets, target_names = build_targets(
        feature_frame,
        horizons=config.horizons,
        order_sizes=config.order_sizes,
        depth=config.book_depth,
        reference_price=config.target_reference_price,
        side="buy",
    )
    valid_mask = np.isfinite(feature_frame[feature_names]).all(axis=1) & np.isfinite(targets[target_names]).all(axis=1)
    feature_frame = feature_frame.loc[valid_mask].reset_index(drop=True)
    targets = targets.loc[valid_mask].reset_index(drop=True)
    if len(feature_frame) == 0:
        raise ValueError("No valid training rows remain after feature and target construction.")
    sequence = make_sequence_tensor(feature_frame, feature_names, config.sequence_length)

    metadata = feature_frame[
        ["timestamp", "event_type", "side", "price", "size", "midprice", "spread", "rolling_vol_10", "depth_imbalance"]
    ].copy()
    return FeatureBatch(
        tabular=feature_frame[feature_names].to_numpy(dtype=np.float32),
        sequence=sequence.astype(np.float32),
        targets=targets[target_names].to_numpy(dtype=np.float32),
        metadata=metadata.reset_index(drop=True),
        target_names=target_names,
        feature_names=feature_names,
    )


def time_series_split(n_rows: int, train_ratio: float, val_ratio: float, test_ratio: float) -> dict[str, np.ndarray]:
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train/val/test ratios must sum to 1.0")
    train_end = int(n_rows * train_ratio)
    val_end = train_end + int(n_rows * val_ratio)
    indices = np.arange(n_rows)
    return {
        "train": indices[:train_end],
        "val": indices[train_end:val_end],
        "test": indices[val_end:],
    }
