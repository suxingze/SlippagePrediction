from __future__ import annotations

import numpy as np
import pandas as pd


def build_feature_frame(book_df: pd.DataFrame, depth: int) -> tuple[pd.DataFrame, list[str]]:
    df = book_df.copy()
    total_bid = np.zeros(len(df))
    total_ask = np.zeros(len(df))

    for level in range(1, depth + 1):
        total_bid += df[f"bid_size_{level}"].to_numpy()
        total_ask += df[f"ask_size_{level}"].to_numpy()

    df["total_bid_depth"] = total_bid
    df["total_ask_depth"] = total_ask
    denom = np.maximum(total_bid + total_ask, 1e-9)
    df["depth_imbalance"] = (total_bid - total_ask) / denom
    df["microprice"] = (
        df["best_ask"].to_numpy() * total_bid + df["best_bid"].to_numpy() * total_ask
    ) / np.maximum(total_bid + total_ask, 1e-9)
    df["book_pressure"] = (df["microprice"] - df["midprice"]) / np.maximum(df["spread"], 1e-6)
    df["queue_bid"] = df["bid_size_1"]
    df["queue_ask"] = df["ask_size_1"]
    df["queue_imbalance"] = (df["queue_bid"] - df["queue_ask"]) / np.maximum(df["queue_bid"] + df["queue_ask"], 1e-9)
    df["signed_event"] = np.where(df["side"] == "buy", 1.0, -1.0)
    df["is_add"] = (df["event_type"] == "add").astype(float)
    df["is_cancel"] = (df["event_type"] == "cancel").astype(float)
    df["is_trade"] = (df["event_type"] == "trade").astype(float)
    df["signed_trade_flow"] = df["signed_event"] * df["size"] * df["is_trade"]
    df["signed_add_flow"] = df["signed_event"] * df["size"] * df["is_add"]
    df["signed_cancel_flow"] = df["signed_event"] * df["size"] * df["is_cancel"]
    df["event_dt"] = df["timestamp"].diff().fillna(0.0)
    df["mid_return_1"] = df["midprice"].pct_change().replace([np.inf, -np.inf], 0.0).fillna(0.0)
    df["rolling_vol_10"] = df["mid_return_1"].rolling(10, min_periods=1).std().fillna(0.0)
    df["event_intensity_10"] = 10.0 / np.maximum(df["event_dt"].rolling(10, min_periods=1).sum(), 1e-6)

    slope_terms = []
    for level in range(1, depth + 1):
        bid_gap = (df["best_bid"] - df[f"bid_price_{level}"]).fillna(0.0)
        ask_gap = (df[f"ask_price_{level}"] - df["best_ask"]).fillna(0.0)
        slope_terms.append((bid_gap * df[f"bid_size_{level}"]).to_numpy())
        slope_terms.append((ask_gap * df[f"ask_size_{level}"]).to_numpy())
    df["book_slope"] = np.sum(np.vstack(slope_terms), axis=0) / np.maximum(total_bid + total_ask, 1e-9)

    feature_names = [
        "midprice",
        "spread",
        "microprice",
        "book_pressure",
        "total_bid_depth",
        "total_ask_depth",
        "depth_imbalance",
        "queue_bid",
        "queue_ask",
        "queue_imbalance",
        "size",
        "signed_event",
        "is_add",
        "is_cancel",
        "is_trade",
        "signed_trade_flow",
        "signed_add_flow",
        "signed_cancel_flow",
        "event_dt",
        "mid_return_1",
        "rolling_vol_10",
        "event_intensity_10",
        "book_slope",
    ]
    return df, feature_names


def make_sequence_tensor(frame: pd.DataFrame, feature_names: list[str], sequence_length: int) -> np.ndarray:
    values = frame[feature_names].to_numpy(dtype=np.float32)
    n_rows, n_features = values.shape
    seq = np.zeros((n_rows, sequence_length, n_features), dtype=np.float32)
    for idx in range(n_rows):
        start = max(0, idx - sequence_length + 1)
        window = values[start : idx + 1]
        seq[idx, -len(window) :, :] = window
    return seq
