"""Backtest-weighted ensemble of local level predictors. Six simple predictors (persistence, mean_4, mean_8, median_13, seasonal_naive, ema_4) are backtested on the last K historical points. Each is weighted inversely by its backtest MAE, and the final forecast is the weighted average. This adapts to the local regime at each origin without parametric assumptions about seasonal shape."""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def _seasonal_naive_at(dates, values, target_date):
    """Value nearest to 52 weeks before target_date using all available data."""
    ref = target_date - pd.Timedelta(days=364)
    diffs = np.abs((dates - ref).days.values)
    if len(diffs) == 0:
        return float(values[0])
    k = min(3, len(diffs))
    top_k = np.argsort(diffs, kind="stable")[:k]
    w = np.exp(-diffs[top_k] / 14.0)
    return float(np.average(values[top_k], weights=w))


def _seasonal_naive_before(dates, values, i):
    """Seasonal naive for backtest: nearest to 52 weeks before dates[i], using data before i."""
    if i == 0:
        return float(values[0])
    ref = dates[i] - pd.Timedelta(days=364)
    sub_dates = dates[:i]
    sub_vals = values[:i]
    diffs = np.abs((sub_dates - ref).days.values)
    if len(diffs) == 0:
        return float(sub_vals[0])
    k = min(3, len(diffs))
    top_k = np.argsort(diffs, kind="stable")[:k]
    w = np.exp(-diffs[top_k] / 14.0)
    return float(np.average(sub_vals[top_k], weights=w))


def _ema_last(values, i, span=4, window=8):
    """EWM of last min(window, i) values before index i with given span."""
    start = max(0, i - window)
    sub = values[start:i]
    if len(sub) == 0:
        return float(values[0])
    s = pd.Series(sub).ewm(span=span).mean()
    return float(s.iloc[-1])


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)
    n = len(values)

    if n == 0:
        return 0.0
    if n < 4:
        return max(0.0, float(values[-1]))

    # Backtest predictors: each predicts values[i] using only data before index i
    def pred_persistence(i):
        return float(values[i - 1])

    def pred_mean_4(i):
        start = max(0, i - 4)
        return float(np.mean(values[start:i]))

    def pred_mean_8(i):
        start = max(0, i - 8)
        return float(np.mean(values[start:i]))

    def pred_median_13(i):
        start = max(0, i - 13)
        return float(np.median(values[start:i]))

    def pred_seasonal(i):
        return _seasonal_naive_before(dates, values, i)

    def pred_ema(i):
        return _ema_last(values, i, span=4, window=8)

    predictors = [
        pred_persistence,
        pred_mean_4,
        pred_mean_8,
        pred_median_13,
        pred_seasonal,
        pred_ema,
    ]

    # Backtest on last K points
    K = min(6, n - 1)
    mae = np.zeros(len(predictors))
    for j in range(K):
        i = n - 1 - j
        actual = values[i]
        for p_idx, pred_fn in enumerate(predictors):
            mae[p_idx] += abs(pred_fn(i) - actual)
    mae /= K

    # Inverse-MAE weights
    weights = 1.0 / (mae + 1.0)
    weights /= weights.sum()

    # Compute each predictor's value at the actual origin
    actual_preds = np.array(
        [
            float(values[-1]),
            float(np.mean(values[-min(4, n) :])),
            float(np.mean(values[-min(8, n) :])),
            float(np.median(values[-min(13, n) :])),
            _seasonal_naive_at(dates, values, target_end),
            _ema_last(values, n, span=4, window=8),
        ]
    )

    pred = float(np.average(actual_preds, weights=weights))
    return max(0.0, pred)


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
