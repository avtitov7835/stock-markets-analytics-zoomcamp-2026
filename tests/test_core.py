import pandas as pd

from sector_rotation.core import add_features, backtest_weights, make_target, pick_weights, score
from sector_rotation.btc import (
    btc_returns_after_costs,
    btc_training_rows,
    mature_training_mask,
    position_from_prediction,
    render_btc_report,
    validate_btc_calendar,
)


def test_target_is_forward_20_sessions():
    prices = pd.Series(range(1, 31), dtype=float)
    assert make_target(prices, 20).iloc[0] == 22 / 2 - 1


def test_features_are_point_in_time():
    prices = pd.Series(range(1, 251), dtype=float)
    frame = add_features(pd.DataFrame({"Close": prices, "Volume": prices * 10}))
    assert abs(frame.loc[100, "mom_5"] - (101 / 96 - 1)) < 1e-12
    assert frame.loc[100, "target_20"] == 122 / 102 - 1
    assert pd.isna(frame.loc[230, "target_20"])


def test_weights_charge_turnover():
    returns = pd.DataFrame({"A": [0.10], "B": [0.00]})
    weights = pd.DataFrame({"A": [1.0], "B": [0.0]})
    result = backtest_weights(returns, weights, cost_bps=10)
    assert abs(result.iloc[0]["return"] - 0.099) < 1e-10


def test_turnover_uses_only_previous_completed_period_to_drift():
    returns = pd.DataFrame({"A": [1.0, 0.0], "B": [0.0, 0.0]}, index=["d1", "d2"])
    weights = pd.DataFrame({"A": [0.5, 0.0], "B": [0.5, 1.0]}, index=returns.index)
    result = backtest_weights(returns, weights)
    assert abs(result.loc["d2", "turnover"] - 4 / 3) < 1e-12


def test_score_reports_metrics():
    metrics = score(pd.Series([0.01, -0.01, 0.02, 0.00]))
    assert set(metrics) == {"cagr", "volatility", "sharpe", "max_drawdown"}


def test_rsi_is_full_scale_for_a_rising_market():
    prices = pd.Series(range(1, 101), dtype=float)
    frame = add_features(pd.DataFrame({"Close": prices}))
    assert frame.loc[50, "rsi_14"] == 100


def test_only_positive_top_three_are_selected():
    signals = pd.DataFrame({"date": ["d"] * 4, "ticker": list("ABCD"), "prediction": [.4, .3, .2, -.1]})
    weights = pick_weights(signals, pd.Index(["d", "e"]), list("ABCD"))
    assert weights.loc["d"].sum() == 1
    assert weights.loc["e"].sum() == 0
    assert set(weights.columns) == set("ABCD")


def test_btc_training_only_uses_labels_matured_by_signal_date():
    available = pd.to_datetime(["2024-01-19", "2024-01-22", "2024-01-23"])
    mask = mature_training_mask(available, pd.Timestamp("2024-01-22"))
    assert mask.tolist() == [True, True, False]


def test_btc_walk_forward_trains_on_all_daily_matured_rows():
    frame = pd.DataFrame({
        "feature": [1.0, 2.0, 3.0],
        "target_20": [0.1, 0.2, 0.3],
        "target_available": pd.to_datetime(["2024-01-20", "2024-01-22", "2024-01-23"]),
    }, index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))
    train = btc_training_rows(frame, pd.Timestamp("2024-01-22"), ["feature"])
    assert train.index.tolist() == frame.index[:2].tolist()


def test_btc_signal_holds_only_for_positive_prediction():
    predictions = pd.Series([-0.02, 0.0, 0.03])
    assert position_from_prediction(predictions).tolist() == [0.0, 0.0, 1.0]


def test_btc_flat_up_down_positions_and_turnover_cost():
    returns = pd.DataFrame({"BTC-USD": [0.1, -0.1, 0.0]})
    weights = pd.DataFrame({"BTC-USD": [1.0, 0.0, 0.0]})
    result = backtest_weights(returns, weights, cost_bps=10)
    assert abs(result.iloc[0]["return"] - 0.099) < 1e-12
    assert abs(result.iloc[1]["return"] + 0.001) < 1e-12
    assert result.iloc[2]["return"] == 0


def test_btc_fee_is_charged_before_period_return():
    returns = pd.DataFrame({"BTC-USD": [0.1, -0.1]})
    weights = pd.DataFrame({"BTC-USD": [1.0, 0.0]})
    result = btc_returns_after_costs(returns, weights, cost_bps=10)
    assert abs(result.iloc[0]["return"] - ((1 - 0.001) * 1.1 - 1)) < 1e-12
    assert abs(result.iloc[1]["return"] + 0.001) < 1e-12


def test_btc_calendar_rejects_missing_daily_observations():
    prices = pd.DataFrame(
        {"Close": [10.0, 11.0], "Volume": [1.0, 1.0]},
        index=pd.to_datetime(["2024-01-01", "2024-01-03"]),
    )
    try:
        validate_btc_calendar(prices)
    except ValueError as exc:
        assert "2024-01-02" in str(exc)
    else:
        raise AssertionError("A missing BTC day must not silently compress the trading calendar")


def test_btc_report_renders_fetch_dates_and_metrics():
    report = {
        "requested_start": "2017-01-01", "fetched_at_utc": "2026-12-07T14:36:00+00:00",
        "cutoff_date_utc": "2026-12-07",
        "first_data_date": "2017-01-01", "last_complete_data_date": "2026-12-06",
        "rows": 3627, "evaluation_start_entry": "2018-12-23",
        "evaluation_end_exit": "2026-12-01", "warmup_signal_rows": 36, "signals": 146,
        "backtest_periods": 145, "unpredicted_periods": 0, "periods_per_year": 18.25,
        "metrics": {
            "btc_strategy": {"cagr": 0.1456, "volatility": 0.5061, "sharpe": 0.5041, "max_drawdown": -0.6552, "average_turnover": 0.4},
            "btc_buy_and_hold": {"cagr": 0.4049, "volatility": 0.6296, "sharpe": 0.8372, "max_drawdown": -0.7229},
            "cash": {"cagr": 0.0, "volatility": 0.0, "sharpe": 0.0, "max_drawdown": 0.0},
        },
        "limitations": ["Yahoo Finance history can change", "no real trades are placed"],
    }
    text = render_btc_report(report)
    assert "2026-12-07T14:36:00+00:00" in text
    assert "2026-12-07" in text
    assert "2017-01-01 through 2026-12-06" in text
    assert "14.56%" in text and "40.49%" in text
    assert "no real trades are placed" in text
    assert "Coin Metrics" not in text
    assert "price/volume features" in text
    assert "btc_strategy_onchain" not in text
