"""Separate BTC-USD daily walk-forward study; no live orders are submitted."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .core import add_features, backtest_weights, score

HORIZON = 20
WARMUP_SIGNALS = 36


def mature_training_mask(
    target_available: pd.Series | pd.DatetimeIndex,
    signal_date: pd.Timestamp,
) -> pd.Series:
    """A label is usable only once its exit close is known at the signal."""
    dates = pd.Series(
        pd.to_datetime(target_available),
        index=getattr(target_available, "index", None),
    )
    return dates.le(pd.Timestamp(signal_date))


def btc_training_rows(
    features: pd.DataFrame,
    signal_date: pd.Timestamp,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Return daily training rows whose features and forward labels are known."""
    target_col = f"target_{HORIZON}"
    matured = mature_training_mask(features["target_available"], signal_date)
    return features.loc[matured].dropna(subset=[target_col, *feature_cols])


def position_from_prediction(prediction: pd.Series) -> pd.Series:
    """Hold BTC only when the predicted simple forward return is positive."""
    return prediction.gt(0).astype(float)


def validate_btc_calendar(data: pd.DataFrame) -> pd.DataFrame:
    """Reject missing or invalid UTC daily bars so row horizons stay calendar days."""
    if not data.index.is_unique:
        raise ValueError("BTC daily data contains duplicate dates")
    data = data.sort_index()
    invalid = (
        data[["Close", "Volume"]].isna().any(axis=1)
        | (data["Close"] <= 0)
        | (data["Volume"] < 0)
    )
    if invalid.any():
        dates = [str(date.date()) for date in data.index[invalid][:5]]
        raise ValueError(f"BTC daily data contains invalid rows: {dates}")
    expected = pd.date_range(data.index.min(), data.index.max(), freq="D")
    missing = expected.difference(data.index)
    if not missing.empty:
        dates = [str(date.date()) for date in missing[:5]]
        raise ValueError(f"BTC daily calendar has missing dates: {dates}")
    return data


def btc_returns_after_costs(
    returns: pd.DataFrame,
    weights: pd.DataFrame,
    cost_bps: float = 10,
) -> pd.DataFrame:
    """Charge turnover cost against capital before applying the period return."""
    gross = backtest_weights(returns, weights, cost_bps=0)
    cost_fraction = gross["turnover"] * cost_bps / 10_000
    net_return = (1 - cost_fraction) * (1 + gross["return"]) - 1
    return pd.DataFrame(
        {"return": net_return, "turnover": gross["turnover"]},
        index=returns.index,
    )


def _close_volume(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        raise RuntimeError("Yahoo Finance returned no BTC-USD data")
    if isinstance(raw.columns, pd.MultiIndex):
        if "BTC-USD" in raw.columns.get_level_values(0):
            data = raw["BTC-USD"]
        elif "BTC-USD" in raw.columns.get_level_values(1):
            data = raw.xs("BTC-USD", axis=1, level=1)
        else:
            raise RuntimeError("Yahoo response does not contain BTC-USD")
    else:
        data = raw
    missing = {"Close", "Volume"} - set(data.columns)
    if missing:
        raise RuntimeError(f"Yahoo response missing BTC fields: {sorted(missing)}")
    return data[["Close", "Volume"]].copy()


def render_btc_report(report: dict) -> str:
    metrics = report["metrics"]
    strategy = metrics["btc_strategy"]
    buy_hold = metrics["btc_buy_and_hold"]
    cash = metrics["cash"]
    cash_sharpe = f"{cash['sharpe']:.2f}" if cash["volatility"] else "N/A"
    limitations = "\n".join(f"- {item}." for item in report["limitations"])
    return f"""# BTC-USD walk-forward simulation

This is a historical research simulation. It sends no orders and is separate from the sector ETF baseline.

## Data and dates

- Source: Yahoo Finance through `yfinance`; ticker `BTC-USD`; daily OHLCV.
- Requested start: {report['requested_start']}. Download completed at {report['fetched_at_utc']}.
- Complete bars used: {report['first_data_date']} through {report['last_complete_data_date']} ({report['rows']:,} rows). The current UTC date at request start ({report['cutoff_date_utc']}) was excluded because its daily candle may be incomplete. The pipeline rejects missing, duplicate, or invalid daily bars rather than compressing the 24/7 calendar.
- Evaluation starts with an entry on {report['evaluation_start_entry']} and ends with an exit on {report['evaluation_end_exit']}.

## Method

The Random Forest uses BTC price/volume features. It uses expanding walk-forward training, and each training label must have exited by the signal close. Signals occur every {HORIZON} daily rows after {report['warmup_signal_rows']} signal intervals of warmup. Volatility features use 365 observations per year.

The label is the raw {HORIZON}-observation simple return from the close one row after the signal through the close {HORIZON + 1} rows after the signal. Thus a signal at close `t` enters at `t+1` and exits at `t+{HORIZON + 1}`. A forecast above zero holds 100% BTC; zero or a negative forecast holds cash. The 10-basis-point charge is applied to turnover before the period return. Performance is annualized by `365 / {HORIZON}` periods per year.

## Results

| Portfolio | CAGR | Volatility | Sharpe | Maximum drawdown |
|---|---:|---:|---:|---:|
| BTC price/volume baseline | {strategy['cagr']:.2%} | {strategy['volatility']:.2%} | {strategy['sharpe']:.2f} | {strategy['max_drawdown']:.2%} |
| BTC buy and hold | {buy_hold['cagr']:.2%} | {buy_hold['volatility']:.2%} | {buy_hold['sharpe']:.2f} | {buy_hold['max_drawdown']:.2%} |
| Cash | {cash['cagr']:.2%} | {cash['volatility']:.2%} | {cash_sharpe} | {cash['max_drawdown']:.2%} |

The strategy averaged {strategy['average_turnover']:.2f} turnover per 20-observation period across {report['backtest_periods']} completed periods. Returns and risk metrics use non-overlapping 20-observation periods. Maximum drawdown is measured only at each period's exit, so losses within a period are not captured. Sharpe for zero-volatility cash is undefined; its JSON value uses zero as a display convention. These results are descriptive and do not establish future performance.

## Limits and outputs

{limitations}
- The simulation omits taxes, financing, custody, exchange fees, and slippage beyond the 10 bps turnover charge.
- Raw OHLCV is not included. Full run metadata is in `summary.json`; the other outputs are `metrics.json`, `predictions.csv`, `periods.csv`, and `equity_curve.png`.

Reproduce from the project directory with:

```bash
PYTHONPATH=src python -m sector_rotation.cli btc --start {report['requested_start']} --output ../results/btc
```
"""


def run_btc(output: Path, start: str = "2017-01-01") -> dict:
    import matplotlib.pyplot as plt
    import yfinance as yf
    from sklearn.ensemble import RandomForestRegressor

    output.mkdir(parents=True, exist_ok=True)
    cutoff_date_utc = datetime.now(timezone.utc).date()
    raw = yf.download("BTC-USD", start=start, auto_adjust=True, progress=False, threads=False)
    fetched_at = datetime.now(timezone.utc).isoformat()
    data = _close_volume(raw)
    data.index = pd.to_datetime(data.index).tz_localize(None).normalize()
    data = data.loc[data.index < pd.Timestamp(cutoff_date_utc)]
    data = validate_btc_calendar(data)
    if len(data) < 20 * WARMUP_SIGNALS + 200:
        raise RuntimeError("Insufficient BTC-USD history for warmup and evaluation")

    features = add_features(data, annualization=365, horizon=HORIZON)
    target_col = f"target_{HORIZON}"
    features["target_available"] = pd.Series(features.index, index=features.index).shift(-(HORIZON + 1))
    signal_dates = data.index[::HORIZON]
    feature_cols = [column for column in features.select_dtypes("number").columns if column != target_col]
    predictions = []
    for position, signal_date in enumerate(signal_dates):
        if position < WARMUP_SIGNALS:
            continue
        train = btc_training_rows(features, signal_date, feature_cols)
        test = features.loc[[signal_date]].dropna(subset=feature_cols)
        if len(train) < 100 or test.empty:
            continue
        model = RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=5,
            max_features=0.8,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(train[feature_cols], train[target_col])
        predictions.append({
            "signal_date": signal_date,
            "predicted_return_20d": float(model.predict(test[feature_cols])[0]),
        })
    if not predictions:
        raise RuntimeError("Walk-forward BTC model produced no predictions")

    predicted = pd.DataFrame(predictions).set_index("signal_date")
    predicted["position"] = position_from_prediction(predicted.predicted_return_20d)
    predicted.reset_index().to_csv(output / "predictions.csv", index=False)

    eval_dates = signal_dates[WARMUP_SIGNALS:]
    eval_dates = eval_dates[features.loc[eval_dates, target_col].notna().to_numpy()]
    realized = features.loc[eval_dates, target_col].rename("BTC-USD").to_frame()
    prediction = predicted.predicted_return_20d.reindex(eval_dates)
    forecast_available = prediction.notna()
    weights = pd.DataFrame(
        {"BTC-USD": predicted.position.reindex(eval_dates).fillna(0.0).to_numpy()},
        index=eval_dates,
    )
    strategy = btc_returns_after_costs(realized, weights, cost_bps=10)
    buy_hold = btc_returns_after_costs(
        realized,
        pd.DataFrame({"BTC-USD": 1.0}, index=eval_dates),
        cost_bps=10,
    )
    cash_returns = pd.Series(0.0, index=eval_dates)
    periods_per_year = 365 / HORIZON
    metrics = {
        "btc_strategy": {
            **score(strategy["return"], periods_per_year),
            "average_turnover": float(strategy.turnover.mean()),
        },
        "btc_buy_and_hold": score(buy_hold["return"], periods_per_year),
        "cash": score(cash_returns, periods_per_year),
    }
    entries = [data.index[data.index.get_loc(date) + 1] for date in eval_dates]
    exits = [data.index[data.index.get_loc(date) + HORIZON + 1] for date in eval_dates]
    actual = features.loc[eval_dates, target_col]
    periods = pd.DataFrame({
        "signal_date": eval_dates,
        "entry_date": entries,
        "exit_date": exits,
        "forecast_available": forecast_available.to_numpy(),
        "predicted_return_20d": prediction.to_numpy(),
        "actual_return_20d": actual.to_numpy(),
        "position": weights["BTC-USD"].to_numpy(),
        "strategy_period_return": strategy["return"].to_numpy(),
        "strategy_turnover": strategy.turnover.to_numpy(),
        "btc_buy_hold_period_return": buy_hold["return"].to_numpy(),
        "cash_period_return": cash_returns.to_numpy(),
    })
    periods["strategy_nav"] = (1 + periods.strategy_period_return).cumprod()
    periods["btc_buy_hold_nav"] = (1 + periods.btc_buy_hold_period_return).cumprod()
    periods["cash_nav"] = 1.0
    periods.to_csv(output / "periods.csv", index=False)

    chart = periods.set_index("exit_date")[
        ["strategy_nav", "btc_buy_hold_nav", "cash_nav"]
    ]
    chart.loc[periods.entry_date.iloc[0]] = 1.0
    chart.sort_index().plot(
        title=f"BTC-USD daily walk-forward through {periods.exit_date.max():%Y-%m-%d}",
        figsize=(10, 5),
    )
    plt.ylabel("Growth of $1")
    plt.tight_layout()
    plt.savefig(output / "equity_curve.png", dpi=150)
    plt.close()

    report = {
        "ticker": "BTC-USD",
        "source": "Yahoo Finance via yfinance",
        "fetched_at_utc": fetched_at,
        "cutoff_date_utc": cutoff_date_utc.isoformat(),
        "requested_start": start,
        "first_data_date": str(data.index.min().date()),
        "last_complete_data_date": str(data.index.max().date()),
        "rows": len(data),
        "signal_frequency_rows": HORIZON,
        "label_semantics": "signal at close t; enter at t+1 close; exit at t+21 close (20 daily observations held)",
        "warmup_signal_rows": WARMUP_SIGNALS,
        "signals": len(predicted),
        "backtest_periods": len(periods),
        "unpredicted_periods": int((~forecast_available).sum()),
        "evaluation_start_entry": str(periods.entry_date.min().date()),
        "evaluation_end_exit": str(periods.exit_date.max().date()),
        "periods_per_year": periods_per_year,
        "metrics_sampling": "non-overlapping 20-observation returns; drawdown observed at period exits",
        "metrics": metrics,
        "limitations": [
            "Yahoo Finance history can change",
            "daily UTC bars are used",
            "no financing, taxes, custody, or slippage beyond 10 bps turnover cost",
            "no real trades are placed",
        ],
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (output / "BTC_report.md").write_text(render_btc_report(report))
    return report
