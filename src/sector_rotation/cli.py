from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor

from .core import add_features, backtest_weights, pick_weights, score
from .btc import run_btc

TICKERS = ["XLC", "XLY", "XLP", "XLE", "XLF", "XLV", "XLI", "XLB", "XLRE", "XLK", "XLU"]


def run(output: Path, start: str = "2018-01-01") -> dict:
    output.mkdir(parents=True, exist_ok=True)
    prices = yf.download(TICKERS + ["SPY"], start=start, auto_adjust=True, progress=False, group_by="ticker")
    if prices.empty or not isinstance(prices.columns, pd.MultiIndex):
        raise RuntimeError("Yahoo Finance returned an empty or unexpected response")
    close = prices.xs("Close", axis=1, level=1)
    missing = sorted(set(TICKERS + ["SPY"]) - set(close.columns))
    if missing:
        raise RuntimeError(f"Yahoo response missing tickers: {missing}")
    close = close[TICKERS + ["SPY"]]
    # Exclude today's bar, which may still be forming in the provider response.
    today_ny = pd.Timestamp(datetime.now(ZoneInfo("America/New_York")).date())
    close = close.loc[close.index.normalize() < today_ny]
    incomplete_rows = int(close.isna().any(axis=1).sum())
    close = close.dropna(subset=TICKERS + ["SPY"], how="any")
    if len(close) < 800:
        raise RuntimeError("Not enough shared history for the walk-forward warmup")

    features = {}
    for ticker in TICKERS:
        aligned_volume = prices[ticker]["Volume"].reindex(close.index)
        features[ticker] = add_features(pd.DataFrame({"Close": close[ticker], "Volume": aligned_volume}, index=close.index))
    spy = add_features(pd.DataFrame({"Close": close["SPY"]}))
    common_dates = close.index
    signal_dates = common_dates[::20]
    rows = []
    for ticker, frame in features.items():
        frame["target_available"] = pd.Series(frame.index, index=frame.index).shift(-21)
        frame["excess_20"] = frame["target_20"] - spy["target_20"]
        sampled = frame.reindex(signal_dates).copy()
        sampled["ticker"] = ticker
        rows.append(sampled)
    panel = pd.concat(rows).sort_index()
    feature_cols = [c for c in panel.select_dtypes("number").columns if c not in {"target_20", "excess_20"}]
    feature_cols.remove("target_available") if "target_available" in feature_cols else None
    predictions = []
    for i, date in enumerate(signal_dates):
        if i < 36:
            continue
        train = panel.loc[panel.target_available.le(date)].dropna(subset=["excess_20", *feature_cols])
        test = panel.loc[panel.index == date].dropna(subset=feature_cols)
        if len(train) < 50 or test.empty:
            continue
        model = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.8, random_state=42, n_jobs=-1)
        model.fit(train[feature_cols], train["excess_20"])
        test = test.copy()
        test["prediction"] = model.predict(test[feature_cols])
        predictions.append(test[["ticker", "prediction"]].assign(date=date))
    if not predictions:
        raise RuntimeError("No walk-forward predictions were produced")
    pred = pd.concat(predictions, ignore_index=True)
    pred.to_csv(output / "predictions.csv", index=False)

    candidate_dates = signal_dates[36:]
    realized_all = pd.DataFrame({t: features[t]["target_20"] for t in TICKERS})
    eval_dates = candidate_dates[realized_all.reindex(candidate_dates).notna().all(axis=1).to_numpy()]
    realized = realized_all.reindex(eval_dates)
    eval_pred = pred[pred.date.isin(eval_dates)]
    weights = pick_weights(eval_pred, dates=eval_dates, tickers=TICKERS)
    strategy = backtest_weights(realized, weights, cost_bps=10)
    equal = backtest_weights(realized, pd.DataFrame(1 / len(TICKERS), index=eval_dates, columns=TICKERS), cost_bps=10)
    spy_returns = spy["target_20"].reindex(eval_dates).copy()
    if len(spy_returns):
        spy_returns.iloc[0] -= 10 / 10_000
    metrics = {
        "top3_sector_rotation": {**score(strategy["return"]), "average_turnover": float(strategy.turnover.mean())},
        "spy_buy_hold": score(spy_returns),
        "equal_weight_sectors": {**score(equal["return"]), "average_turnover": float(equal.turnover.mean())},
    }
    periods = pd.DataFrame({
        "signal_date": eval_dates,
        "entry_date": [common_dates[common_dates.get_loc(d) + 1] for d in eval_dates],
        "exit_date": [common_dates[common_dates.get_loc(d) + 21] for d in eval_dates],
        "strategy_period_return": strategy["return"].to_numpy(),
        "strategy_turnover": strategy["turnover"].to_numpy(),
        "spy_period_return": spy_returns.to_numpy(),
        "equal_weight_period_return": equal["return"].to_numpy(),
        "equal_weight_turnover": equal["turnover"].to_numpy(),
    })
    periods["strategy_nav"] = (1 + periods.strategy_period_return).cumprod()
    periods["spy_nav"] = (1 + periods.spy_period_return).cumprod()
    periods["equal_weight_nav"] = (1 + periods.equal_weight_period_return).cumprod()
    periods.to_csv(output / "backtest_returns.csv", index=False)
    curves = periods.set_index("exit_date")[["strategy_nav", "spy_nav", "equal_weight_nav"]]
    curves.loc[eval_dates[0]] = 1.0
    curves = curves.sort_index()
    curves.plot(title=f"20-session walk-forward through {periods.exit_date.max():%Y-%m-%d}", figsize=(10, 5))
    plt.ylabel("Growth of $1")
    plt.tight_layout()
    plt.savefig(output / "equity_curve.png", dpi=150)
    plt.close()
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    report = {
        "rows": len(panel), "signals": len(pred), "backtest_periods": len(eval_dates),
        "incomplete_price_rows_removed": incomplete_rows,
        "signal_start": str(pred.date.min()), "signal_end": str(pred.date.max()),
        "backtest_start": str(periods.entry_date.min()), "backtest_end": str(periods.exit_date.max()),
        "tickers": sorted(pred.ticker.unique().tolist()), "metrics": metrics,
        "note": "Educational historical simulation only; no live trades are placed.",
    }
    (output / "run_summary.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Sector ETF research pipeline (no trading)")
    parser.add_argument("command", choices=["run", "btc"])
    parser.add_argument("--output")
    parser.add_argument("--start")
    args = parser.parse_args()
    if args.command == "btc":
        output = Path(args.output or "../results/btc")
        report = run_btc(output, args.start or "2017-01-01")
    else:
        output = Path(args.output or "results")
        report = run(output, args.start or "2018-01-01")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
