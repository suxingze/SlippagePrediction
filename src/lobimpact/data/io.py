from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_EVENT_COLUMNS = ["timestamp", "event_type", "side", "price", "size"]
LOBSTER_MESSAGE_COLUMNS = ["timestamp", "event_code", "order_id", "size", "price", "direction"]


def load_table(path: str, file_format: str) -> pd.DataFrame:
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    if file_format == "csv":
        return pd.read_csv(data_path)
    if file_format == "parquet":
        return pd.read_parquet(data_path)
    raise ValueError(f"Unsupported file format: {file_format}")


def normalize_event_stream(events: pd.DataFrame) -> pd.DataFrame:
    missing = [col for col in REQUIRED_EVENT_COLUMNS if col not in events.columns]
    if missing:
        raise ValueError(f"Event stream is missing required columns: {missing}")

    normalized = events.copy()
    normalized = normalized[REQUIRED_EVENT_COLUMNS + [c for c in normalized.columns if c not in REQUIRED_EVENT_COLUMNS]]
    normalized["timestamp"] = pd.to_numeric(normalized["timestamp"], errors="coerce")
    normalized["price"] = pd.to_numeric(normalized["price"], errors="coerce")
    normalized["size"] = pd.to_numeric(normalized["size"], errors="coerce")
    normalized["event_type"] = normalized["event_type"].astype(str).str.lower().replace(
        {
            "limit": "add",
            "insert": "add",
            "new": "add",
            "delete": "cancel",
            "remove": "cancel",
            "execution": "trade",
            "fill": "trade",
        }
    )
    normalized["side"] = normalized["side"].astype(str).str.lower().replace(
        {
            "bid": "buy",
            "b": "buy",
            "1": "buy",
            "ask": "sell",
            "a": "sell",
            "-1": "sell",
        }
    )
    normalized = normalized.dropna(subset=["timestamp", "price", "size"])
    normalized = normalized[normalized["event_type"].isin(["add", "cancel", "trade"])]
    normalized = normalized[normalized["side"].isin(["buy", "sell"])]
    normalized = normalized.sort_values("timestamp").reset_index(drop=True)
    return normalized


def normalize_book_snapshot(snapshots: pd.DataFrame, depth: int) -> pd.DataFrame:
    required = ["timestamp"]
    for level in range(1, depth + 1):
        required.extend(
            [f"bid_price_{level}", f"bid_size_{level}", f"ask_price_{level}", f"ask_size_{level}"]
        )
    missing = [col for col in required if col not in snapshots.columns]
    if missing:
        raise ValueError(f"Book snapshot data is missing required columns: {missing}")

    normalized = snapshots.copy()
    normalized["timestamp"] = pd.to_numeric(normalized["timestamp"], errors="coerce")
    for col in required[1:]:
        normalized[col] = pd.to_numeric(normalized[col], errors="coerce")
    normalized = normalized.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    normalized["event_type"] = normalized.get("event_type", "snapshot")
    normalized["side"] = normalized.get("side", "buy")
    normalized["price"] = normalized.get("price", normalized["ask_price_1"])
    normalized["size"] = normalized.get("size", normalized["ask_size_1"])
    normalized["best_bid"] = normalized["bid_price_1"]
    normalized["best_ask"] = normalized["ask_price_1"]
    normalized["midprice"] = (normalized["best_bid"] + normalized["best_ask"]) / 2.0
    normalized["spread"] = (normalized["best_ask"] - normalized["best_bid"]).clip(lower=0.0)
    return normalized


def load_lobster_pair(message_path: str, orderbook_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    message = pd.read_csv(message_path, header=None)
    orderbook = pd.read_csv(orderbook_path, header=None)
    if len(message) != len(orderbook):
        raise ValueError("LOBSTER message and orderbook files must have the same number of rows.")
    return message, orderbook


def normalize_lobster_sample(
    message: pd.DataFrame,
    orderbook: pd.DataFrame,
    depth: int,
    price_scale: float,
) -> pd.DataFrame:
    if message.shape[1] < 6:
        raise ValueError("LOBSTER message file must have at least 6 columns.")
    expected_cols = 4 * depth
    if orderbook.shape[1] < expected_cols:
        raise ValueError(f"LOBSTER orderbook file must have at least {expected_cols} columns for depth {depth}.")

    msg = message.iloc[:, :6].copy()
    msg.columns = LOBSTER_MESSAGE_COLUMNS
    msg["timestamp"] = pd.to_numeric(msg["timestamp"], errors="coerce")
    msg["size"] = pd.to_numeric(msg["size"], errors="coerce")
    msg["price"] = pd.to_numeric(msg["price"], errors="coerce") / price_scale
    msg["event_code"] = pd.to_numeric(msg["event_code"], errors="coerce").astype("Int64")
    msg["direction"] = pd.to_numeric(msg["direction"], errors="coerce").astype("Int64")

    event_map = {
        1: "add",
        2: "cancel",
        3: "cancel",
        4: "trade",
        5: "trade",
        6: "cross",
        7: "auction",
    }
    msg["event_type"] = msg["event_code"].map(event_map).fillna("other")
    msg["side"] = msg["direction"].map({1: "buy", -1: "sell"}).fillna("buy")

    book = orderbook.iloc[:, :expected_cols].copy()
    columns: list[str] = []
    for level in range(1, depth + 1):
        columns.extend(
            [
                f"ask_price_{level}",
                f"ask_size_{level}",
                f"bid_price_{level}",
                f"bid_size_{level}",
            ]
        )
    book.columns = columns
    for col in columns:
        book[col] = pd.to_numeric(book[col], errors="coerce")

    price_columns = [c for c in columns if "price" in c]
    size_columns = [c for c in columns if "size" in c]
    book[price_columns] = book[price_columns] / price_scale
    book[size_columns] = book[size_columns].fillna(0.0)
    book["best_bid"] = book["bid_price_1"]
    book["best_ask"] = book["ask_price_1"]
    book["midprice"] = (book["best_bid"] + book["best_ask"]) / 2.0
    book["spread"] = (book["best_ask"] - book["best_bid"]).clip(lower=0.0)

    normalized = pd.concat(
        [
            msg[["timestamp", "event_type", "side", "price", "size"]],
            book,
        ],
        axis=1,
    )
    normalized = normalized.dropna(subset=["timestamp", "best_bid", "best_ask", "midprice"]).reset_index(drop=True)
    normalized = normalized[normalized["event_type"].isin(["add", "cancel", "trade"])].reset_index(drop=True)
    return normalized
