from __future__ import annotations

import numpy as np
import pandas as pd

from lobimpact.labels.targets import build_targets


def test_target_builder_returns_joint_slippage_and_impact() -> None:
    frame = pd.DataFrame(
        {
            "midprice": [100.0, 100.01, 100.02],
            "microprice": [100.0, 100.01, 100.02],
            "spread": [0.02, 0.02, 0.02],
            "best_bid": [99.99, 100.0, 100.01],
            "best_ask": [100.01, 100.02, 100.03],
            "ask_price_1": [100.01, 100.02, 100.03],
            "ask_size_1": [50.0, 50.0, 50.0],
            "bid_price_1": [99.99, 100.0, 100.01],
            "bid_size_1": [50.0, 50.0, 50.0],
        }
    )
    targets, names = build_targets(
        frame,
        horizons=[1],
        order_sizes=[25.0],
        depth=1,
        reference_price="midprice",
        side="buy",
    )
    assert names == ["slippage_h1_q25", "impact_h1_q25"]
    assert np.isfinite(targets[names].to_numpy()).all()
