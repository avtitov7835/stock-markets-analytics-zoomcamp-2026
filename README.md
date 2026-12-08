# US Sector ETF Rotation (Zoomcamp Capstone)

Research question: do technical features rank the 11 State Street sector ETFs by their next-20-session return? A walk-forward Random Forest predicts excess return over SPY. The simulation is research only and never places trades.

## Setup

This project targets Python 3.13. From this folder:

```bash
uv python install 3.13
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Run the pipeline

```bash
PYTHONPATH=src python -m sector_rotation.cli run --start 2018-01-01 --output ../results
PYTHONPATH=src python -m sector_rotation.cli btc --start 2017-01-01 --output ../results/btc
pytest
python scripts/hw1_calculations.py --output ../results/hw1_calculations.json
jupyter notebook notebooks/sector_rotation.ipynb
```

The notebook can be opened with its working directory set to either this project folder or `project/notebooks`. Notebook dependencies (`notebook`, `ipykernel`) are included in `requirements.txt`.

`predictions.csv` has signal date, ETF, and predicted 20-session excess return. `backtest_returns.csv` distinguishes `signal_date`, `entry_date`, `exit_date`, each strategy's period return, turnover, and NAV. The final 20-session predictions are saved, but periods without a fully observed exit are excluded from backtest metrics. `metrics.json` and `equity_curve.png` report the evaluated period; the chart title shows its end date. Raw data are fetched at run time and are not included in this deliverable.

The capstone CLI supports `run` for sector ETFs and `btc` for the separate BTC study. Run the reproducible HW1 calculator from this project folder with `python scripts/hw1_calculations.py --output ../results/hw1_calculations.json`. It makes one Wikipedia table request and Yahoo Finance requests for the assignment time windows. It needs `requests`, `lxml`, `pandas`, and `yfinance`; these are declared in `requirements.txt`. The answer document at `../HW1_answers.md` records the source date and should be checked against the generated JSON after each run because source data can change.

## Separate BTC-USD study

Run `PYTHONPATH=src python -m sector_rotation.cli btc --start 2017-01-01 --output ../results/btc`. The command downloads daily BTC-USD OHLCV from Yahoo Finance, excludes the current UTC date because its daily candle may still be open, and rejects duplicate, invalid, or missing daily dates. A successful run writes summary and metric JSON files, walk-forward predictions, period returns, an equity chart, and a run-specific `BTC_report.md`. The checked-in results snapshot currently has no chart: its old chart showed the removed on-chain model, and the latest rerun did not replace it after Matplotlib reported that it could not find a writable font-cache directory. Set a writable `MPLCONFIGDIR` before rerunning. The command does not save raw prices or place orders.

The BTC model uses point-in-time price and volume features with an expanding Random Forest. Only labels whose exit close is known by the signal date enter training. It predicts a forward 20-observation simple return, signals every 20 daily rows after 36 signal intervals of warmup, and holds 100% BTC for positive predictions or cash otherwise. A signal at close `t` enters at `t+1` and exits at `t+21`. The 10 bps turnover charge is applied before period returns. Metrics annualize non-overlapping periods at `365 / 20`; maximum drawdown is measured at period exits, so within-period losses are not included. Raw data are not saved. The generated report records the data range, results, and limitations.

## Optional cron example (host timezone: Asia/Ho_Chi_Minh)

The host uses Asia/Ho_Chi_Minh. This schedule runs Tuesday through Saturday at 13:15 local time, after the prior US weekday close year-round: that is 01:15 EST or 02:15 EDT in New York on the same local calendar date. The CLI excludes rows dated on the current New York calendar date, so an unfinished current-session candle is not used. First create the absolute results directory and replace paths with the real project location; then add the entry to the user's crontab. Cron is not installed by this project.

```cron
15 13 * * 2-6 cd /absolute/path/project && TZ=Asia/Ho_Chi_Minh PYTHONPATH=src .venv/bin/python -m sector_rotation.cli run --output /absolute/path/results >> /absolute/path/results/pipeline.log 2>&1
```

## Method and limits

Universe: XLC, XLY, XLP, XLE, XLF, XLV, XLI, XLB, XLRE, XLK, XLU; SPY is the benchmark. Signals occur every 20 shared trading sessions. Features include momentum, rolling volatility, moving-average gaps, drawdown, RSI, MACD, Bollinger width, and volume. Labels enter at the next session close and exit after 20 sessions. Training uses only labels whose exit date is no later than the signal date. Incomplete price dates are removed from the shared calendar and counted in the run summary. Backtest return gaps for active holdings raise an error. Costs are 10 basis points per dollar of turnover; benchmark buy costs are also included. Historical results do not predict future returns. Do not upload raw data to GitHub.
