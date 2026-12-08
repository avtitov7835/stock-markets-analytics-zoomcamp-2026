"""Small, transparent building blocks for an educational sector ETF backtest."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_target(close: pd.Series, horizon: int = 20) -> pd.Series:
    """Signal at close t; enter at t+1 close and exit after horizon sessions."""
    return close.shift(-(horizon + 1)) / close.shift(-1) - 1


def add_features(frame: pd.DataFrame, annualization: int = 252, horizon: int = 20) -> pd.DataFrame:
    """Add 20+ point-in-time technical features and forward target."""
    close = frame["Close"].astype(float)
    out = pd.DataFrame(index=frame.index)
    for n in (5, 10, 20, 60, 120):
        out[f"mom_{n}"] = close / close.shift(n) - 1
    returns = close.pct_change()
    for n in (10, 20, 60):
        out[f"vol_{n}"] = returns.rolling(n).std() * np.sqrt(annualization)
        out[f"ma_gap_{n}"] = close / close.rolling(n).mean() - 1
        out[f"drawdown_{n}"] = close / close.rolling(n).max() - 1
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["rsi_14"] = (100 - 100 / (1 + rs)).where(loss.ne(0), 100.0)
    out.loc[gain.eq(0) & loss.eq(0), "rsi_14"] = 50.0
    ema12, ema26 = close.ewm(span=12, adjust=False).mean(), close.ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]
    ma20, sd20 = close.rolling(20).mean(), close.rolling(20).std()
    out["bollinger_width_20"] = 4 * sd20 / ma20
    if "Volume" in frame:
        out["volume_change_5"] = frame["Volume"].pct_change(5)
        out["volume_ratio_20"] = frame["Volume"] / frame["Volume"].rolling(20).mean()
    out[f"target_{horizon}"] = make_target(close, horizon)
    return out.replace([np.inf, -np.inf], np.nan)


def backtest_weights(returns: pd.DataFrame, weights: pd.DataFrame, cost_bps: float = 10) -> pd.DataFrame:
    """Rebalance, drift holdings by returns, and charge costs on actual turnover."""
    if not returns.index.equals(weights.index):
        raise ValueError("Returns and weights must share the same calendar")
    aligned = weights.reindex(columns=returns.columns).fillna(0)
    if (aligned.ne(0) & returns.isna()).any().any():
        raise ValueError("Missing realized return for an active holding")
    rows, prior = [], pd.Series(0.0, index=returns.columns)
    prior_returns = pd.Series(0.0, index=returns.columns)
    cash = 1.0
    for date in returns.index:
        target = aligned.loc[date]
        pretrade = prior * (1 + prior_returns)
        cash_value = cash
        total = pretrade.sum() + cash_value
        drifted = pretrade / total if total else prior
        turnover = (target - drifted).abs().sum()
        gross = (target * returns.loc[date].fillna(0)).sum()
        net = gross - turnover * cost_bps / 10_000
        rows.append((net, turnover))
        prior, prior_returns, cash = target, returns.loc[date].fillna(0), 1 - target.sum()
    return pd.DataFrame(rows, index=returns.index, columns=["return", "turnover"])


def score(returns: pd.Series, periods_per_year: float = 252 / 20) -> dict[str, float]:
    returns = returns.dropna()
    if returns.empty:
        return {"cagr": 0.0, "volatility": 0.0, "sharpe": 0.0, "max_drawdown": 0.0}
    wealth = pd.concat([pd.Series([1.0]), (1 + returns).cumprod().reset_index(drop=True)], ignore_index=True)
    years = len(returns) / periods_per_year
    cagr = wealth.iloc[-1] ** (1 / years) - 1 if years else 0.0
    vol = returns.std(ddof=1) * np.sqrt(periods_per_year) if len(returns) > 1 else 0.0
    sharpe = returns.mean() / returns.std(ddof=1) * np.sqrt(periods_per_year) if len(returns) > 1 and returns.std(ddof=1) else 0.0
    drawdown = wealth / wealth.cummax() - 1
    return {"cagr": float(cagr), "volatility": float(vol), "sharpe": float(sharpe), "max_drawdown": float(drawdown.min())}


def pick_weights(predictions: pd.DataFrame, dates: pd.Index, tickers: list[str], top_k: int = 3) -> pd.DataFrame:
    """Long-only equal weights for up to k positive excess-return forecasts."""
    result = pd.DataFrame(0.0, index=dates, columns=tickers)
    for date, rows in predictions.groupby("date"):
        chosen = rows.loc[rows.prediction > 0].nlargest(top_k, "prediction")
        if len(chosen):
            result.loc[date, chosen.ticker] = 1 / len(chosen)
    return result
