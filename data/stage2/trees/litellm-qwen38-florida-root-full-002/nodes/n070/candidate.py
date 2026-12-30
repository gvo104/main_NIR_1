#!/usr/bin/env python3
"""
Short-lag weekly seasonal ETS (Exponential Smoothing) for influenza admissions forecasting.

Mechanism:
- Parse dates with pd.to_datetime, coerce admissions with pd.to_numeric(errors='coerce'),
  drop nonfinite rows, clip negatives to 0, sort by date.
- If empty, prediction=0.
- If target_end_date <= last_date, prediction=last_value.
- Else compute lag_days = (target_end_date - last_date).days and
  steps = max(1, int(round(lag_days / 7))).
- If lag_days <= 28, len(df) >= 104, and steps <= 13:
  - Resample to weekly (W-SAT) to ensure a regular time index.
  - Fit statsmodels ExponentialSmoothing with seasonal_periods=52, trend='add',
    damped_trend=True, seasonal='add', initialization_method='estimated',
    enforce_stationarity=False.
  - prediction = max(0, forecast(steps)[-1]).
- If ETS fit or forecast is nonfinite, use damped ratio fallback:
  - A_t = nearest history value to (target_end_date - 364d) within 7d.
  - A_l = nearest history value to (last_date - 364d) within 7d.
  - If A_t > 0 and A_l > 0: prediction = A_t * (1 + 0.5*(clamp(last_value/A_l, 0.5, 2.0) - 1)).
  - Else: prediction = A_t if A_t > 0 else last_value.
- If lag_days > 28 (long-lag regime):
  - A_t = nearest to (target_end_date - 364d) within 7d, else nearest to
    (target_end_date - 365d) within 28d.
  - If valid use A_t else last_value.

Applicability: At short lead times (<=28 days) with sufficient history (>=104 weeks),
a state-space seasonal model captures both the short-term trajectory and the prior-year
seasonal shape, avoiding the information loss of using only a single prior-year anchor.
This should reduce repeated fallback or persistence predictions on short-lag origins.

Deviation from parent: Replaces the parent's isinstance scalar filter with
pd.to_numeric(errors='coerce') for more robust numeric parsing. Adds the ETS seasonal
branch as the primary short-lag mechanism, falling back to the parent's damped ratio
when ETS fails or is inapplicable.
"""

import json
import os
import math
import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def find_nearest_value(df, target_date, max_days=7):
    """Find the admissions value at the history date closest to target_date,
    accepting only dates within max_days. Returns None if no suitable date found."""
    if df.empty:
        return None
    date_diffs = (df["date"] - target_date).abs()
    min_diff = date_diffs.min()
    if min_diff <= timedelta(days=max_days):
        closest_idx = date_diffs.idxmin()
        val = df["admissions"].iloc[closest_idx]
        if (
            isinstance(val, (int, float, np.integer, np.floating))
            and math.isfinite(val)
            and val >= 0
        ):
            return float(val)
    return None


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    if os.path.exists(history_path):
        df = pd.read_csv(history_path)
    else:
        df = pd.DataFrame(columns=["date", "admissions"])

    if df.empty or "admissions" not in df.columns:
        prediction = 0.0
    else:
        # Parse dates and coerce admissions to numeric
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

        # Drop rows with nonfinite dates or admissions
        df = df.dropna(subset=["date", "admissions"]).reset_index(drop=True)

        # Clip negative values to 0
        df["admissions"] = df["admissions"].clip(lower=0)

        # Sort by date
        df = df.sort_values("date").reset_index(drop=True)

        if df.empty:
            prediction = 0.0
        else:
            last_date = df["date"].iloc[-1]
            last_value = float(df["admissions"].iloc[-1])

            # If target_end_date is not after last_date, just use last_value
            if target_end_date <= last_date:
                prediction = last_value
            else:
                lag_days = (target_end_date - last_date).days
                steps = max(1, int(round(lag_days / 7)))

                if lag_days <= 28 and len(df) >= 104 and steps <= 13:
                    # Try ETS seasonal model
                    prediction = None
                    try:
                        from statsmodels.tsa.holtwinters import ExponentialSmoothing

                        # Create a regular weekly series anchored on Saturday
                        series = df.set_index("date")["admissions"]
                        series_weekly = series.resample("W-SAT").last().dropna()

                        # Ensure we have enough data for seasonal decomposition
                        if len(series_weekly) >= 104:
                            model = ExponentialSmoothing(
                                series_weekly,
                                seasonal_periods=52,
                                trend="add",
                                damped_trend=True,
                                seasonal="add",
                                initialization_method="estimated",
                                enforce_stationarity=False,
                            )
                            fit = model.fit()
                            fc = fit.forecast(steps)
                            pred_val = float(np.asarray(fc)[-1])
                            if math.isfinite(pred_val):
                                prediction = max(0.0, pred_val)
                    except Exception:
                        prediction = None

                    if prediction is None:
                        # Damped ratio fallback
                        target_prior = target_end_date - timedelta(days=364)
                        last_prior = last_date - timedelta(days=364)

                        A_t = find_nearest_value(df, target_prior, max_days=7)
                        A_l = find_nearest_value(df, last_prior, max_days=7)

                        if A_t is not None and A_t > 0 and A_l is not None and A_l > 0:
                            ratio = last_value / A_l
                            ratio = max(0.5, min(2.0, ratio))
                            prediction = A_t * (1.0 + 0.5 * (ratio - 1.0))
                        elif A_t is not None and A_t > 0:
                            prediction = A_t
                        else:
                            prediction = last_value
                else:
                    # Long-lag regime: prior-year anchor
                    target_prior_364 = target_end_date - timedelta(days=364)
                    A_t = find_nearest_value(df, target_prior_364, max_days=7)

                    if A_t is None or A_t <= 0:
                        target_prior_365 = target_end_date - timedelta(days=365)
                        A_t = find_nearest_value(df, target_prior_365, max_days=28)

                    if A_t is not None and A_t > 0:
                        prediction = A_t
                    else:
                        prediction = last_value

        # Clip to nonnegative
        prediction = max(0.0, prediction)

    # Ensure finite
    if not math.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
