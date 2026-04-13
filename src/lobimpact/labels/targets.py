from __future__ import annotations

import numpy as np
import pandas as pd


def _estimate_fill_price(row: pd.Series, order_size: float, side: str, depth: int) -> float:
    remaining = order_size
    notional = 0.0
    for level in range(1, depth + 1):
        px = row[f"ask_price_{level}"] if side == "buy" else row[f"bid_price_{level}"]
        qty = row[f"ask_size_{level}"] if side == "buy" else row[f"bid_size_{level}"]
        if not np.isfinite(px):
            continue
        take = min(remaining, float(qty))
        notional += take * float(px)
        remaining -= take
        if remaining <= 1e-9:
            break
    if remaining > 1e-9:
        tail_px = row["best_ask"] + 0.5 * row["spread"] if side == "buy" else row["best_bid"] - 0.5 * row["spread"]
        notional += remaining * tail_px
    return notional / max(order_size, 1e-9)


def build_targets(
    frame: pd.DataFrame,
    horizons: list[int],
    order_sizes: list[float],
    depth: int,
    reference_price: str,
    side: str = "buy",
) -> tuple[pd.DataFrame, list[str]]:
    targets = pd.DataFrame(index=frame.index)
    names: list[str] = []
    reference = frame[reference_price].to_numpy()

    for horizon in horizons:
        future_mid = frame["midprice"].shift(-horizon).ffill().to_numpy()
        for order_size in order_sizes:
            fill_prices = frame.apply(
                _estimate_fill_price,
                axis=1,
                order_size=order_size,
                side=side,
                depth=depth,
            ).to_numpy()
            sign = 1.0 if side == "buy" else -1.0
            slippage = sign * (fill_prices - reference)
            impact = sign * (future_mid - fill_prices)
            slip_name = f"slippage_h{horizon}_q{int(order_size)}"
            impact_name = f"impact_h{horizon}_q{int(order_size)}"
            targets[slip_name] = slippage
            targets[impact_name] = impact
            names.extend([slip_name, impact_name])

    return targets, names
