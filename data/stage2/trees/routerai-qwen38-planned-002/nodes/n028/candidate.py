"""Additive ETS with 52-week seasonality and damped trend for influenza forecasting.
Fits statsmodels ExponentialSmoothing to jointly estimate level, trend, and seasonal
shape from all available data. Blends with parent's seasonal-anchor approach,
weighting ETS more heavily when more seasonal cycles are available in the history.
Falls back to parent logic if ETS fails or produces non-finite results.
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def parent_forecast(history, task):
    """Original parent: seasonal anchor blended with gap-dependent persistence."""
    target_end = pd.Timestamp(task["target_end_date"])
    history = history.sort_values("date").reset_index(drop=True)
    last_obs_date = history["date"].iloc[-1]
    last_obs_val = float(history["admissions"].iloc[-1])
    gap_days = (target_end - last_obs_date).days
    anchor_date = target_end - pd.Timedelta(weeks=52)
    diffs = (history["date"] - anchor_date).abs()
    idx = diffs.idxmin()
    last_year_val = float(history["admissions"].loc[idx])
    anchor_dist_days = float(diffs.loc[idx].days)
    if anchor_dist_days <= 28:
        seasonal_forecast = last_year_val
    else:
        seasonal_forecast = last_obs_val
    w = min(1.0, gap_days / 28.0)
    forecast_val = (1.0 - w) * last_obs_val + w * seasonal_forecast
    twelve_weeks_ago = last_obs_date - pd.Timedelta(weeks=12)
    recent_count = int((history["date"] >= twelve_weeks_ago).sum())
    if len(history) >= 8 and recent_count >= 4:
        last4 = history["admissions"].iloc[-4:]
        prev4 = history["admissions"].iloc[-8:-4]
        slope = float(last4.mean() - prev4.mean())
        if abs(slope) > 0.10 * last_obs_val:
            trend_adj = w * slope * (gap_days / 7.0) * 0.5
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
        if isinstance(fc, pd.DataFrame):
            pred = float(fc.iloc[-1, 0])
        else:
            pred = float(fc.iloc[-1])
        if np.isfinite(pred) and pred >= 0:
            return pred
        return None
    except Exception:
        return None


def forecast(history, task):
    ets_pred = ets_forecast(history, task)
    parent_pred = parent_forecast(history, task)
    if ets_pred is not None:
        n = len(history)
        # Weight ETS more when we have closer to 2+ full seasonal cycles
        w_ets = min(1.0, max(0.35, (n - 52) / 52.0))
        pred = w_ets * ets_pred + (1.0 - w_ets) * parent_pred
    else:
        pred = parent_pred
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
