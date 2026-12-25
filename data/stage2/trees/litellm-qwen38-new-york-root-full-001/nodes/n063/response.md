

```python
"""
Deseasonalized trend blend: seasonal ratio + deseasonalized linear trend.

Mechanism:
  1. Read history.csv and task.json. Filter to date <= issue_date.
  2. Compute lag = (target_end_date - last_observation_date).days.
  3. If lag <= 21 (short-lag branch):
     a) Seasonal-ratio prediction (same as parent):
        - Find p_target: admissions at observation closest to (target_end_date - 364d), tol 7d.
        - Find p_last: admissions at observation closest to (last_date - 364d), tol 7d.
        - If last > 0, p_last > 0, p_target found:
            ratio_pred = last * clip(p_target / p_last, 0.25, 4.0)
          Else ratio_pred = last.
     b) Deseasonalized trend prediction:
        - Take the last min(8, len(history)) rows.
        - For each row, find the prior-year value (date - 364d, tolerance 7d).
        - If found and > 0, compute ratio_i = admissions_i / prior_year_i.
        - Collect (day_offset, ratio_i) pairs where day_offset is days from first of these rows.
        - If at least 3 valid pairs: fit linear regression on (day_offset, ratio_i),
          extrapolate to the target day_offset to get r_target.
          deseasonalized_trend = p_target * max(0, r_target).
        - If p_target is None or <= 0, or fewer than 3 valid ratio pairs,
          fall back to the raw trend prediction.
     c) Final prediction = 0.5 * ratio_pred + 0.5 * deseasonalized_trend.
  4. If lag > 21 (long-lag branch):
     - Seasonal naive: closest obs to (target_end_date - 364d) within 7d.
     - Fallback: median of all admissions.
  5. Clamp to nonnegative; replace non-finite with 0.
  6. If history is empty: prediction = 0.

Applicability: All 35 rolling origins. The deseasonalized trend captures the
year-over-year level evolution by fitting a trend on the ratio of current
admissions to prior-year admissions, then scaling by the prior-year target
value. This corrects the under-prediction of the raw trend during rising flu
phases where seasonal acceleration is conflated with level change.

Deviations: Implements planner direction n030-d001. The raw trend from the
parent is replaced by the deseasonalized trend in the short-lag blend.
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


def _raw_trend_prediction(df, target_end_date):
    """
    Fit a linear regression on the last min(6, len) rows using day-offset
    from the first of those rows as the predictor. Extrapolate to target_end_date.
    Returns the predicted value (clipped to >= 0) or the last value as fallback.
    """
    n = min(6, len(df))
    if n < 3:
        return float(df["admissions"].iloc[-1])

    recent = df.iloc[-n:].reset_index(drop=True)
    x0 = recent["date"].iloc[0]
    x = (recent["date"] - x0).dt.days.values.astype(float)
    y = recent["admissions"].values.astype(float)

    x_target = (target_end_date - x0).days

    try:
        if np.allclose(y, y[0]):
            return max(0.0, y[0])
        slope, intercept = np.polyfit(x, y, 1)
        pred = intercept + slope * x_target
    except Exception:
        return float(df["admissions"].iloc[-1])

    if not np.isfinite(pred):
        return float(df["admissions"].iloc[-1])

    return max(0.0, pred)


def _deseasonalized_trend_prediction(df, target_end_date, p_target):
    """
    For the last min(8, len) weeks, compute the ratio of admissions to the
    prior-year value at the same calendar position. Fit a linear trend on
    these ratios and extrapolate to the target date. Multiply by p_target
    to get the deseasonalized trend prediction.

    Returns the prediction (float >= 0) or None if insufficient data.
    """
    if p_target is None or p_target <= 0:
        return None

    n = min(8, len(df))
    if n < 3:
        return None

    recent = df.iloc[-n:].reset_index(drop=True)
    x0 = recent["date"].iloc[0]
    x_target = (target_end_date - x0).days

    ratios = []
    day_offsets = []

    for i in range(len(recent)):
        row_date = recent["date"].iloc[i]
        admissions_i = float(recent["admissions"].iloc[i])

        # Find prior-year value
        prior_date = row_date - pd.Timedelta(days=364)
        prior_val = _find_closest(df, prior_date, tol_days=7)

        if prior_val is not None and prior_val > 0:
            ratio_i = admissions_i / prior_val
            day_offset_i = (row_date - x0).days
            ratios.append(ratio_i)
            day_offsets.append(day_offset_i)

    if len(ratios) < 3:
        return None

    x = np.array(day_offsets, dtype=float)
    y = np.array(ratios, dtype=float)

    try:
        if np.allclose(y, y[0]):
            r_target = y[0]
        else:
            slope, intercept = np.polyfit(x, y, 1)
            r_target = intercept + slope * x_target
    except Exception:
        return None

    if not np.isfinite(r_target):
        return None

    pred = p_target * max(0.0, r_target)
    return max(0.0, pred)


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
            # Short-lag branch
            last = float(history.loc[history["date"].idxmax(), "admissions"])

            # --- Seasonal ratio prediction (same as parent) ---
            p_target_date = target_end_date - pd.Timedelta(days=364)
            p_target = _find_closest(history, p_target_date, tol_days=7)

            p_last_date = last_date - pd.Timedelta(days=364)
            p_last = _find_closest(history, p_last_date, tol_days=7)

            if last > 0 and p_last is not None and p_last > 0 and p_target is not None:
                factor = min(4.0, max(0.25, p_target / p_last))
                ratio_pred = last * factor
            else:
                ratio_pred = last

            # --- Deseasonalized trend prediction ---
            deseasonalized_trend = _deseasonalized_trend_prediction(
                history, target_end_date, p_target
            )

            if deseasonalized_trend is None:
                # Fall back to raw trend
                deseasonalized_trend = _raw_trend_prediction(history, target_end_date)

            # --- Blend ---
            prediction = 0.5 * ratio_pred + 0.5 * deseasonalized_trend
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