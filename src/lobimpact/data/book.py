from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


def _best_prices(book_side: dict[float, float], reverse: bool, depth: int) -> tuple[np.ndarray, np.ndarray]:
    if not book_side:
        return np.full(depth, np.nan), np.zeros(depth)
    prices = sorted(book_side.keys(), reverse=reverse)[:depth]
    sizes = [book_side[p] for p in prices]
    if len(prices) < depth:
        pad = depth - len(prices)
        prices += [np.nan] * pad
        sizes += [0.0] * pad
    return np.asarray(prices, dtype=float), np.asarray(sizes, dtype=float)


def reconstruct_book(events: pd.DataFrame, depth: int) -> pd.DataFrame:
    bids: dict[float, float] = defaultdict(float)
    asks: dict[float, float] = defaultdict(float)
    snapshots: list[dict[str, float]] = []

    for row in events.itertuples(index=False):
        book = bids if row.side == "buy" else asks
        sign = 1.0 if row.event_type == "add" else -1.0
        if row.event_type == "trade":
            sign = -1.0
        book[row.price] = max(0.0, book[row.price] + sign * row.size)
        if book[row.price] <= 1e-9:
            book.pop(row.price, None)

        bid_prices, bid_sizes = _best_prices(bids, reverse=True, depth=depth)
        ask_prices, ask_sizes = _best_prices(asks, reverse=False, depth=depth)
        best_bid = bid_prices[0] if np.isfinite(bid_prices[0]) else np.nan
        best_ask = ask_prices[0] if np.isfinite(ask_prices[0]) else np.nan
        mid = np.nan
        spread = np.nan
        if np.isfinite(best_bid) and np.isfinite(best_ask):
            mid = (best_bid + best_ask) / 2.0
            spread = max(best_ask - best_bid, 0.0)
        snapshot: dict[str, float] = {
            "timestamp": row.timestamp,
            "event_type": row.event_type,
            "side": row.side,
            "price": row.price,
            "size": row.size,
            "best_bid": best_bid,
            "best_ask": best_ask,
            "midprice": mid,
            "spread": spread,
        }
        for level in range(depth):
            snapshot[f"bid_price_{level+1}"] = bid_prices[level]
            snapshot[f"ask_price_{level+1}"] = ask_prices[level]
            snapshot[f"bid_size_{level+1}"] = bid_sizes[level]
            snapshot[f"ask_size_{level+1}"] = ask_sizes[level]
        snapshots.append(snapshot)

    book_df = pd.DataFrame(snapshots)
    book_df["midprice"] = book_df["midprice"].ffill().bfill()
    book_df["spread"] = book_df["spread"].ffill().fillna(0.0)
    return book_df
