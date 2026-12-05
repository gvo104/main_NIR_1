"""Distance-weighted linear seasonal interpolation with smooth gap blending.
Replaces the parent's single-point seasonal anchor with a weighted linear
regression over a +/-4-week window around (target_end - 52 weeks), using
exponential distance weights. Smooth sigmoid blending replaces hard thresholds,
and a distance penalty reduces seasonal reliance when the anchor is imprecise.
Blends with ETS when sufficient history is available, preserving the parent's
dual-component structure while improving the seasonal estimate quality.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def improved_seasonal_forecast(history, task):
    """Weighted linear regression in a window around the seasonal anchor."""
    target_end = pd.Timestamp(task["target_end_date"])
    history = history.sort_values("date").reset_index(drop=True)
    last_obs_date = history["date"].iloc[-1]
    last_obs_val = float(history["admissions"].iloc[-1])
    gap_days = (target_end - last_obs_date).days

    anchor_date = target_end - pd.Timedelta(weeks=52)
    diffs_days = (history["date"] - anchor_date).abs().dt.days
    mask = diffs_days <= 28
    W = history[mask]

    if len(W) == 0:
        seasonal_estimate = last_obs_val
        anchor_dist = float("inf")
    elif len(W) == 1:
        seasonal_estimate = float(W["admissions"].iloc[0])
        anchor_dist = float(diffs_days[mask].iloc[0])
    else:
        x = (W["date"] - anchor_date).dt.days.astype(float).values
        y = W["admissions"].astype(float).values
        weights = np.exp(-np.abs(x) / 14.0)

        w_sum = np.sum(weights)
        x_mean = np.sum(weights * x) / w_sum
        y_mean = np.sum(weights * y) / w_sum
        x_c = x - x_mean
        y_c = y - y_mean

        denom = np.sum(weights * x_c**2)
        if denom > 1e-10:
            b = np.sum(weights * x_c * y_c) / denom
            a = y_mean - b * x_mean
        else:
            a = y_mean

        seasonal_estimate = max(0.0, a)
        anchor_dist = float(diffs_days[mask].min())

    # Smooth sigmoid weight based on gap
    w_seasonal = 1.0 / (1.0 + np.exp(-(gap_days - 14.0) / 7.0))

    # Distance penalty: reduce seasonal reliance when anchor is far
    if np.isinf(anchor_dist):
        dist_penalty = 1.0
    else:
        dist_penalty = min(1.0, anchor_dist / 42.0)

    effective_w = w_seasonal * (1.0 - 0.5 * dist_penalty)

    forecast_val = (1.0 - effective_w) * last_obs_val + effective_w * seasonal_estimate

    # Trend adjustment (same logic as parent)
    twelve_weeks_ago = last_obs_date - pd.Timedelta(weeks=12)
    recent_count = int((history["date"] >= twelve_weeks_ago).sum())
    if len(history) >= 8 and recent_count >= 4:
        last4 = history["admissions"].iloc[-4:]
        prev4 = history["admissions"].iloc[-8:-4]
        slope = float(last4.mean() - prev4.mean())
        if abs(slope) > 0.10 * last_obs_val:
            trend_adj = effective_w * slope * (gap_days / 7.0) * 0.5
            forecast_val += trend_adj

    return max(0.0, forecast_val)


def ets_forecast(history, task):
    """Fit additive ETS with 52-week seasonality and damped trend."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    target_end = pd.Timestamp(task["target_end_date"])
    history = history.sort_values("date").reset_index(drop=True)
    s = history.set_index("date")["admissions"].astype(float)
    s = s.resample("7D").last().dropna()
    if len(s) < 60:
        return None
    last_date = s.index[-1]
    gap_days = (target_end - last_date).days
    n_steps = round(gap_days / 7)
    if n_steps <= 0:
        return float(s.iloc[-1])
    try:
        model = ExponentialSmoothing(
            s,
            trend="add",
            seasonal="add",
            seasonal_periods=52,
            damped_trend=True,
            initialization_method="estimated",
        )
        fitted = model.fit(method="L-BFGS-B", maxiter=500)
        fc = fitted.forecast(n_steps)
        pred = (
            float(fc.iloc[-1, 0])
            if isinstance(fc, pd.DataFrame)
            else float(fc.iloc[-1])
        )
        if np.isfinite(pred) and pred >= 0:
            return pred
        return None
    except Exception:
        return None


def forecast(history, task):
    improved_pred = improved_seasonal_forecast(history, task)
    ets_pred = ets_forecast(history, task)

    if ets_pred is not None:
        n = len(history)
        w_ets = min(1.0, max(0.35, (n - 52) / 52.0))
        pred = w_ets * ets_pred + (1.0 - w_ets) * improved_pred
    else:
        pred = improved_pred

    return max(0.0, float(pred))


def main():
    history = pd.read_csv("input/history.csv", parse_dates=["date"])
    task = json.loads(Path("input/task.json").read_text())
    prediction = float(forecast(history, task))
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0
    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": prediction}, allow_nan=False)
    )


if __name__ == "__main__":
    main()
