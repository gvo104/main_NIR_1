

```python
"""
Adaptive blend weight via trend R² (direction n030-d000).

Mechanism:
  1. Read history.csv and task.json; filter to date <= issue_date.
  2. Compute lag = (target_end_date - last_obs_date).days.
  3. If lag <= 21 (short-lag branch):
     a) Compute ratio_pred: last * clip(p_target/p_last, 0.25, 4.0),
        with fallback to last if seasonal references unavailable.
     b) Compute trend_pred: linear fit on last min(6, len) rows,
        extrapolate to target_end_date, clip to 0.
     c) NEW: Compute R² of the linear fit.
        R² = 1 - SS_res/SS_tot.
        If SS_tot == 0, set R² = 0.
        If R² < 0, clamp to 0.
        If R² > 1, clamp to 1.
     d) weight_trend = R².
        prediction = (1 - weight_trend) * ratio_pred + weight_trend * trend_pred.
     e) Fallback: if fewer than 3 rows for trend fit or polyfit fails,
        set weight_trend = 0.5 (revert to parent's equal blend).
  4. If lag > 21 (long-lag branch): seasonal naive (unchanged from parent).
  5. Clamp to nonnegative; replace non-finite with 0.

Applicability: All 35 rolling origins. The adaptive weight gives more trust
to the trend when the recent 6-week pattern is well-described by a line
(high R²), and more trust to the seasonal ratio when the trend is noisy
or non-linear (low R²).

Deviations: None. Implements planner direction n030-d000 exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def _find_closest(df, target_ts, tol_days=7):
    """Return the admissions value at the row closest to target_ts within tol_days, or None."""
    if df.empty:
        return None
    diff = (df["date"] - target_ts).abs()
    mask = diff <= pd.Timedelta(days=tol_days)
    if not mask.any():
        return None
    closest_idx = diff[mask].idxmin()
    return float(df.loc[closest_idx, "admissions"])


def _trend_prediction_and_r2(df, target_end_date):
    """
    Fit a linear regression on the last min(6, len) rows using day-offset
    from the first of those rows as the predictor. Extrapolate to target_end_date.
    Returns (trend_pred, r_squared) where trend_pred is clipped to >= 0
    and r_squared is in [0, 1]. If the fit is not possible, returns
    (last_value, None) to signal the caller to use fallback weight.
    """
    n = min(6, len(df))
    if n < 3:
        return float(df["admissions"].iloc[-1]), None

    recent = df.iloc[-n:].reset_index(drop=True)
    x0 = recent["date"].iloc[0]
    x = (recent["date"] - x0).dt.days.values.astype(float)
    y = recent["admissions"].values.astype(float)

    # Target day-offset
    x_target = (target_end_date - x0).days

    # Linear regression: y = a + b*x
    try:
        if np.allclose(y, y[0]):
            # All same value, slope is 0, R² is undefined (SS_tot=0)
            return max(0.0, y[0]), 0.0

        slope, intercept = np.polyfit(x, y, 1)
        pred = intercept + slope * x_target
    except Exception:
        return float(df["admissions"].iloc[-1]), None

    if not np.isfinite(pred):
        return float(df["admissions"].iloc[-1]), None

    trend_pred = max(0.0, pred)

    # Compute R²
    y_hat = intercept + slope * x
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))

    if ss_tot == 0:
        r2 = 0.0
    else:
        r2 = 1.0 - ss_res / ss_tot

    # Clamp R² to [0, 1]
    r2 = max(0.0, min(1.0, r2))

    return trend_pred, r2


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Keep only observations published by issue_date
    history = history[history["date"] <= issue_date].reset_index(drop=True)

    if history.empty:
        prediction = 0.0
    else:
        last_date = history["date"].max()
        lag = (target_end_date - last_date).days

        if lag <= 21:
            # Short-lag branch: adaptive blend of seasonal ratio + linear trend
            last = float(history.loc[history["date"].idxmax(), "admissions"])

            # --- Seasonal ratio prediction ---
            p_target_date = target_end_date - pd.Timedelta(days=364)
            p_target = _find_closest(history, p_target_date, tol_days=7)

            p_last_date = last_date - pd.Timedelta(days=364)
            p_last = _find_closest(history, p_last_date, tol_days=7)

            if last > 0 and p_last is not None and p_last > 0 and p_target is not None:
                factor = min(4.0, max(0.25, p_target / p_last))
                ratio_pred = last * factor
            else:
                ratio_pred = last

            # --- Trend prediction and R² ---
            trend_pred, r2 = _trend_prediction_and_r2(history, target_end_date)

            # --- Adaptive blend ---
            if r2 is None:
                # Fallback: revert to parent's equal blend
                weight_trend = 0.5
            else:
                weight_trend = r2

            prediction = (1.0 - weight_trend) * ratio_pred + weight_trend * trend_pred
        else:
            # Long-lag branch: seasonal naive
            analogue_date = target_end_date - pd.Timedelta(days=364)
            prediction = _find_closest(history, analogue_date, tol_days=7)
            if prediction is None:
                prediction = float(history["admissions"].median())

    # Clamp to nonnegative and ensure finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```