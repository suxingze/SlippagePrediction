# LOB Short-Horizon Liquidity and Market Impact Forecasting

Research-oriented forecasting pipeline for short-horizon liquidity, slippage, and market impact prediction from limit-order-book data, with execution-oriented evaluation.

This repository now includes a real-data experiment on **LOBSTER AAPL 10-level data** and reports both predictive accuracy and simulated execution cost reduction.

## Real LOBSTER AAPL Result

Dataset:

- Source: `LOBSTER` sample
- Symbol: `AAPL`
- Date: `2012-06-21`
- Depth: `10 levels`
- Samples after preprocessing: `400,391`
- Features: `23`
- Targets: `18`
- Horizons: `10, 20, 50` events
- Hypothetical order sizes: `100, 300, 500`

Best model:

- `LightGBM` was automatically selected as the execution simulation model based on lowest average test `MAE`

Representative predictive results from [outputs/lobster_aapl_2012_06_21_best_sim/lightgbm_metrics.csv](/e:/SlippagePrediction/outputs/lobster_aapl_2012_06_21_best_sim/lightgbm_metrics.csv:1):

- `slippage_h10_q100`: `MAE 0.00429`, `RMSE 0.00929`, `R^2 0.898`
- `impact_h10_q100`: `MAE 0.01266`, `RMSE 0.01913`, `R^2 0.685`
- `impact_h50_q500`: `MAE 0.03584`, `RMSE 0.04545`, `R^2 0.321`

Execution-oriented result from [outputs/lobster_aapl_2012_06_21_best_sim/simulation_summary.csv](/e:/SlippagePrediction/outputs/lobster_aapl_2012_06_21_best_sim/simulation_summary.csv:1):

- Simulation model: `lightgbm`
- Baseline mean cost: `0.00041468`
- Policy mean cost: `0.00033589`
- Cost reduction: `18.9997%`
- Baseline variance: `1.2805e-05`
- Policy variance: `9.7080e-06`

This is the main empirical result of the current project version: on real LOBSTER AAPL sample data, the best-performing tabular model improves simulated execution cost by about `19%` relative to the immediate-execution baseline.

## Results Table

Average test metrics on the current real LOBSTER AAPL run:

| Model | Avg MAE | Avg R^2 | Used For Simulation |
| --- | ---: | ---: | --- |
| LightGBM | 0.01830 | 0.6152 | Yes |
| Ridge | 0.02048 | 0.5739 | No |
| LSTM | 0.04877 | -1.2046 | No |

Execution outcome:

| Simulation Model | Baseline Mean Cost | Policy Mean Cost | Cost Reduction |
| --- | ---: | ---: | ---: |
| LightGBM | 0.00041468 | 0.00033589 | 18.9997% |

## What The Pipeline Does

- Reconstructs or normalizes order book states from event streams, snapshots, or LOBSTER paired files
- Engineers microstructure features such as spread, depth imbalance, microprice, queue statistics, and event-flow signals
- Builds multi-horizon labels for hypothetical order sizes
- Trains tabular baselines and a deep sequence model
- Evaluates both regression quality and execution-oriented cost reduction via a simple simulator

## Supported Data Sources

- `synthetic`: internal generator for end-to-end smoke testing
- `event_stream`: row-wise order events replayed into a top-k book
- `book_snapshot`: pre-built LOB snapshots with `bid_price_i`, `bid_size_i`, `ask_price_i`, `ask_size_i`
- `lobster`: paired LOBSTER `message` and `orderbook` files

## Quickstart

Install:

```bash
pip install -e .[dev]
```

Run the synthetic default experiment:

```bash
lob-impact run --config configs/default.yaml --output-dir outputs/default_run
```

Run the real LOBSTER AAPL sample experiment:

```bash
lob-impact run --config configs/lobster_sample.yaml --output-dir outputs/lobster_aapl_2012_06_21_best_sim
```

Run tests:

```bash
python -m pytest -q
```

## LOBSTER Input Format

LOBSTER mode expects two aligned files:

- `message`: 6-column event file with `time, type, order_id, size, price, direction`
- `orderbook`: `4 x depth` columns arranged as `ask_price_1, ask_size_1, bid_price_1, bid_size_1, ...`

The loader maps common LOBSTER event codes into the internal schema:

- `1 -> add`
- `2,3 -> cancel`
- `4,5 -> trade`

Current real-data config:

- [configs/lobster_sample.yaml](/e:/SlippagePrediction/configs/lobster_sample.yaml:1)

Current real-data files:

- [LOBSTER_SampleFile_AAPL_2012-06-21_10/AAPL_2012-06-21_34200000_57600000_message_10.csv](/e:/SlippagePrediction/LOBSTER_SampleFile_AAPL_2012-06-21_10/AAPL_2012-06-21_34200000_57600000_message_10.csv:1)
- [LOBSTER_SampleFile_AAPL_2012-06-21_10/AAPL_2012-06-21_34200000_57600000_orderbook_10.csv](/e:/SlippagePrediction/LOBSTER_SampleFile_AAPL_2012-06-21_10/AAPL_2012-06-21_34200000_57600000_orderbook_10.csv:1)

## Repository Layout

```text
configs/
src/lobimpact/
tests/
outputs/
```

## Notes

- On the current real sample, `LightGBM` outperforms both `Ridge` and the current `LSTM` setup.
- The deep model is included as a baseline for future tuning, but it is not the best execution model in the present configuration.
- Execution simulation now defaults to the best available model by average test `MAE`, and records the chosen model in the output reports.
