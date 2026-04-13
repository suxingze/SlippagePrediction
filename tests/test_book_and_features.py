from __future__ import annotations

import numpy as np
import pandas as pd

from lobimpact.data.book import reconstruct_book
from lobimpact.features.engineering import build_feature_frame, make_sequence_tensor


def test_book_reconstruction_keeps_non_negative_spread() -> None:
    events = pd.DataFrame(
        [
            {"timestamp": 1.0, "event_type": "add", "side": "buy", "price": 99.99, "size": 20.0},
            {"timestamp": 2.0, "event_type": "add", "side": "sell", "price": 100.01, "size": 20.0},
            {"timestamp": 3.0, "event_type": "trade", "side": "buy", "price": 99.99, "size": 5.0},
        ]
    )
    book = reconstruct_book(events, depth=2)
    assert (book["spread"] >= 0.0).all()
    assert np.isfinite(book["midprice"]).all()


def test_feature_engineering_outputs_expected_columns_and_sequence_shape() -> None:
    events = pd.DataFrame(
        [
            {"timestamp": 1.0, "event_type": "add", "side": "buy", "price": 99.99, "size": 20.0},
            {"timestamp": 2.0, "event_type": "add", "side": "sell", "price": 100.01, "size": 18.0},
            {"timestamp": 3.0, "event_type": "add", "side": "buy", "price": 99.98, "size": 10.0},
            {"timestamp": 4.0, "event_type": "trade", "side": "sell", "price": 100.01, "size": 6.0},
        ]
    )
    book = reconstruct_book(events, depth=2)
    frame, feature_names = build_feature_frame(book, depth=2)
    seq = make_sequence_tensor(frame, feature_names, sequence_length=3)
    assert "microprice" in feature_names
    assert "depth_imbalance" in feature_names
    assert seq.shape == (len(frame), 3, len(feature_names))
