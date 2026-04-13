from __future__ import annotations

import numpy as np
import pandas as pd

from lobimpact.config import SyntheticConfig


def generate_synthetic_lob_events(n_events: int, config: SyntheticConfig) -> pd.DataFrame:
    rng = np.random.default_rng(config.seed)
    price = config.start_price
    timestamp = 0.0
    bid_anchor = price - config.tick_size
    ask_anchor = price + config.tick_size
    bid_depth = np.linspace(150, 60, config.levels)
    ask_depth = np.linspace(140, 55, config.levels)
    rows: list[dict[str, float | str]] = []

    for event_id in range(n_events):
        timestamp += float(rng.exponential(1.0))
        imbalance = (bid_depth.sum() - ask_depth.sum()) / max(bid_depth.sum() + ask_depth.sum(), 1.0)
        drift = 0.002 * imbalance + rng.normal(0.0, config.tick_size * 0.25)
        price = max(config.tick_size, price + drift)
        bid_anchor = round(price - config.tick_size, 4)
        ask_anchor = round(price + config.tick_size, 4)

        buy_prob = 0.5 + 0.15 * np.tanh(imbalance)
        event_type = rng.choice(["add", "cancel", "trade"], p=[0.52, 0.23, 0.25])
        side = rng.choice(["buy", "sell"], p=[buy_prob, 1.0 - buy_prob])
        level = int(rng.integers(0, config.levels))
        base_price = bid_anchor - level * config.tick_size if side == "buy" else ask_anchor + level * config.tick_size
        size = float(max(1.0, rng.gamma(shape=2.0, scale=18.0)))

        if side == "buy":
            bid_depth[level] = max(1.0, bid_depth[level] + size * (1.0 if event_type == "add" else -0.7))
        else:
            ask_depth[level] = max(1.0, ask_depth[level] + size * (1.0 if event_type == "add" else -0.7))

        rows.append(
            {
                "event_id": event_id,
                "timestamp": timestamp,
                "event_type": str(event_type),
                "side": str(side),
                "price": round(base_price, 4),
                "size": round(size, 4),
            }
        )

    return pd.DataFrame(rows)
