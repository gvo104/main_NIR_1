

```python
#!/usr/bin/env python3
"""
Short-lag seasonal-ratio fallback to target prior-year level.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days
- If lag_days <= 28 (short-lag regime):
  - A_t: nearest history value to (target_end_date - 364 days) within 7 days,
    retry with 365 days if not found
  - A_l: nearest history value to (last_date - 364 days) within 7 days,
    retry with 365 days if not found
  - L: last finite nonnegative value
  - If A_l is finite positive and A_t is not None and 0.5 <= A_t/A_l <= 2.0:
    prediction = L * (1 + 0.5 * (A_t/A_l - 1))
  - Else if A_t is finite nonnegative:
    prediction = 0.5 * L + 0.5 * A_t  (fallback for zero denominator,
    missing A_l, or ratio outside bounds)
  - Else:
    prediction = L
- If lag_days > 28 (long-lag regime):
  - 52-week Holt-Winters with prior-year anchor fallback (same as parent)

Applicability: The fallback blend 0.5*L + 0.5*A_t replaces the parent's
repeated last-value forecast when the seasonal ratio is invalid, providing
a target-date-specific signal that should reduce MAE on the 28 short-lag
origins where the prior-year denominator is missing, zero, or the ratio
falls outside [0.5, 2.0].

Deviation: None. The implementation follows the direction exactly.
"""

import json
import os
import math
import pandas as pd
import numpy as np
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
        if isinstance(val, (int, float)) and math.isfinite(val) and val >= 0:
            return float(val)
    return None


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    if os.path.exists(history_path):
        df = pd.read_csv(history_path, parse_dates=["date"])
    else:
        df = pd.DataFrame(columns=["date", "admissions"])

    if df.empty or "admissions" not in df.columns:
        prediction = 0.0
    else:
        # Sort by date and retain only finite nonnegative admissions
        df = df.sort_values("date").reset_index(drop=True)
        df = df[
            df["admissions"].apply(
                lambda x: isinstance(x, (int, float)) and math.isfinite(x) and x >= 0
            )
        ].reset_index(drop=True)

        if df.empty:
            prediction = 0.0
        else:
            last_date = df["date"].iloc[-1]
            last_value = float(df["admissions"].iloc[-1])

            lag_days = (target_end_date - last_date).days

            if lag_days <= 28:
                # Short-lag regime: seasonal-ratio with target-prior-year fallback
                # A_t: nearest to target_end_date - 364 days (retry 365)
                target_prior_364 = target_end_date - timedelta(days=364)
                A_t = find_nearest_value(df, target_prior_364, max_days=7)
                if A_t is None:
                    target_prior_365 = target_end_date - timedelta(days=365)
                    A_t = find_nearest_value(df, target_prior_365, max_days=7)

                # A_l: nearest to last_date - 364 days (retry 365)
                last_prior_364 = last_date - timedelta(days=364)
                A_l = find_nearest_value(df, last_prior_364, max_days=7)
                if A_l is None:
                    last_prior_365 = last_date - timedelta(days=365)
                    A_l = find_nearest_value(df, last_prior_365, max_days=7)

                if A_l is not None and A_l > 0 and A_t is not None:
                    ratio = A_t / A_l
                    if 0.5 <= ratio <= 2.0:
                        prediction = last_value * (1.0 + 0.5 * (ratio - 1.0))
                    else:
                        # Fallback: blend last value with target prior-year level
                        prediction = 0.5 * last_value + 0.5 * A_t
                elif A_t is not None:
                    # A_l missing or zero, but A_t available
                    prediction = 0.5 * last_value + 0.5 * A_t
                else:
                    # A_t missing entirely
                    prediction = last_value
            else:
                # Long-lag regime: 52-week Holt-Winters with fallback
                weeks = max(1, int(round(lag_days / 7)))
                prediction = None

                if len(df) >= 52:
                    try:
                        from statsmodels.tsa.holtwinters import ExponentialSmoothing

                        values = df["admissions"].values.astype(float)
                        model = ExponentialSmoothing(
                            values,
                            trend="add",
                            seasonal="add",
                            seasonal_periods=52,
                            dampening_trend=True,
                            initialization_method="estimated",
                        )
                        fit = model.fit(maxiter=100)
                        fc = fit.forecast(weeks)
                        pred_val = float(fc.iloc[-1])
                        if math.isfinite(pred_val):
                            prediction = pred_val
                    except Exception:
                        prediction = None

                # Fallback: prior-year anchor
                if prediction is None:
                    target_prior = target_end_date - timedelta(days=365)
                    date_diffs = (df["date"] - target_prior).abs()
                    min_diff = date_diffs.min()

                    if min_diff <= timedelta(days=28):
                        closest_idx = date_diffs.idxmin()
                        val = df["admissions"].iloc[closest_idx]
                        if (
                            isinstance(val, (int, float))
                            and math.isfinite(val)
                            and val >= 0
                        ):
                            prediction = float(val)
                        else:
                            prediction = last_value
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
```