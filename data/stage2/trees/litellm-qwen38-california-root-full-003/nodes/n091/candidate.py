"""
Long-lag spring-to-winter seasonal transfer with short-lag YoY ratio.

Primary mechanisms:
1. Short lag (7-21 days): YoY seasonal ratio (parent mechanism).
   v_last * clip(v_pt / v_pl, 0.5, 3.0) where v_pt is the prior-year
   value near the target date and v_pl is the prior-year value near
   the last observed date.

2. Long lag (>= 100 days): Seasonal transfer prediction.
   When the last observation is in spring and the target is in winter,
   the prior-year spring-to-winter transition ratio captures the
   seasonal shape that the parent lookup discards.
   - If n >= 104, first try Holt-Winters additive (damped trend, 52-week).
   - If HW is unavailable or n < 104, compute:
     v_last * clip(v_pt / v_pl, 0.25, 3.0)
     where v_pt = closest to target_end_date - 364d (within 21d),
           v_pl = closest to last_date - 364d (within 21d).
   - If conditions are not met (v_last <= 0, v_pl <= 0, lookup missing,
     or non-finite result), fall through to multi-year seasonal lookup.

3. Middle lag (22-99 days): Holt-Winters if n >= 104, then multi-year lookup.

Fallbacks: multi-year seasonal lookup (k=1,2,3, weights exp(-0.5*k)),
then overall mean. All predictions clipped to finite nonnegative values.

Deviation note: The clip bounds for the long-lag transfer are (0.25, 3.0)
as specified by the direction, differing from the short-lag bounds (0.5, 3.0).
This wider lower bound allows the transfer to express stronger downward
seasonal transitions when the prior spring was unusually high.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_value(dates, y, anchor_date, max_days=21):
    """
    Find the admissions value on the date closest to anchor_date,
    provided it is within max_days. Returns None if no observation
    is within the window.
    """
    date_diffs = np.abs((dates - anchor_date).days).values
    min_diff = np.min(date_diffs)
    if min_diff > max_days:
        return None
    idx = int(np.argmin(date_diffs))
    return float(y[idx])


def multi_year_seasonal_lookup(dates, y, target_end_date):
    """
    For each year offset k=1,2,3, find observations within ±21 days of
    target_end_date - k*364. Weight each by exp(-0.5*k).
    Return the weighted average, or None if no observations found.
    """
    values = []
    weights = []

    for k in range(1, 4):
        anchor_date = target_end_date - pd.Timedelta(days=364 * k)
        date_diffs = np.abs((dates - anchor_date).days).values
        mask = date_diffs <= 21
        if np.any(mask):
            w_k = np.exp(-0.5 * k)
            for i in np.where(mask)[0]:
                values.append(y[i])
                weights.append(w_k)

    if not values:
        return None

    values = np.array(values)
    weights = np.array(weights)
    total_weight = np.sum(weights)
    if total_weight == 0:
        return None
    return float(np.sum(values * weights) / total_weight)


def try_holt_winters(y, target_lag_days):
    """
    Attempt Holt-Winters additive with damped trend and 52-week seasonality.
    Returns prediction or None on failure.
    """
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        target_lag_weeks = max(1, round(target_lag_days / 7))
        model = ExponentialSmoothing(
            y,
            trend="add",
            damped_trend=True,
            seasonal="add",
            seasonal_periods=52,
            initialization_method="estimated",
        )
        fitted = model.fit()
        forecast = fitted.forecast(target_lag_weeks)
        result = float(forecast[-1])
        if np.isfinite(result):
            return result
    except Exception:
        pass
    return None


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only rows with date <= issue_date (defensive filter)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    last_date = dates[-1]
    target_lag_days = (target_end_date - last_date).days

    prediction = None

    # Step 1: Short lag YoY ratio (7-21 days)
    if 7 <= target_lag_days <= 21:
        v_last = float(y[-1])
        anchor_pt = target_end_date - pd.Timedelta(days=364)
        v_pt = find_closest_value(dates, y, anchor_pt, max_days=21)
        anchor_pl = last_date - pd.Timedelta(days=364)
        v_pl = find_closest_value(dates, y, anchor_pl, max_days=21)

        if v_pt is not None and v_pl is not None:
            if v_pl > 0:
                ratio = v_pt / v_pl
                ratio = float(np.clip(ratio, 0.5, 3.0))
                prediction = v_last * ratio
            elif v_pt > 0:
                prediction = v_pt

    # Step 2: Long lag (>= 100 days) - seasonal transfer
    if (prediction is None or not np.isfinite(prediction)) and target_lag_days >= 100:
        # Try Holt-Winters first if n >= 104
        if n >= 104:
            prediction = try_holt_winters(y, target_lag_days)

        # If HW unavailable or n < 104, compute transfer prediction
        if prediction is None or not np.isfinite(prediction):
            v_last = float(y[-1])
            anchor_pt = target_end_date - pd.Timedelta(days=364)
            v_pt = find_closest_value(dates, y, anchor_pt, max_days=21)
            anchor_pl = last_date - pd.Timedelta(days=364)
            v_pl = find_closest_value(dates, y, anchor_pl, max_days=21)

            if (
                v_last > 0
                and v_pt is not None
                and np.isfinite(v_pt)
                and v_pl is not None
                and v_pl > 0
            ):
                ratio = v_pt / v_pl
                ratio = float(np.clip(ratio, 0.25, 3.0))
                prediction = v_last * ratio

    # Step 3: Middle lag (22-99 days) - try Holt-Winters
    if (
        prediction is None or not np.isfinite(prediction)
    ) and 22 <= target_lag_days <= 99:
        if n >= 104:
            prediction = try_holt_winters(y, target_lag_days)

    # Step 4: Multi-year seasonal lookup
    if prediction is None or not np.isfinite(prediction):
        prediction = multi_year_seasonal_lookup(dates, y, target_end_date)

    # Step 5: Overall mean
    if prediction is None or not np.isfinite(prediction):
        prediction = float(np.mean(y))

    # Final clip to nonnegative finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = float(np.mean(y))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
