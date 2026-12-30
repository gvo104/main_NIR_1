

```python
#!/usr/bin/env python3
"""
52-week Holt-Winters for long lag with anchor fallback.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days
- If lag_days <= 28 (short-lag regime):
  - Damped seasonal-ratio persistence (same as parent)
- If lag_days > 28 (long-lag regime):
  - weeks = max(1, int(round(lag_days / 7)))
  - If at least 52 rows available:
    - Fit ExponentialSmoothing(trend='add', seasonal='add', seasonal_periods=52,
      dampening_trend=True, initialization_method='estimated', maxiter=100)
    - prediction = forecast(weeks)[-1]
  - If fit fails, fewer than 52 rows, or nonfinite result:
    - Fall back to parent long branch: nearest history date to (target_end_date - 365 days) within 28 days
    - If found and finite nonnegative, use that value; otherwise last_value
- Clip to nonnegative and write finite prediction.

Applicability: For long lead times (161-203 days), the 52-week additive Holt-Winters
model uses the current level, damped trend, and seasonal state to forecast 23-29 weeks
ahead. This should improve long-lag forecasts when the current season level differs
from last year, reducing repeated prior-year-only long-lag predictions.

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
                # Short-lag regime: damped seasonal-ratio persistence
                target_prior = target_end_date - timedelta(days=364)
                last_prior = last_date - timedelta(days=364)

                A_t = find_nearest_value(df, target_prior, max_days=7)
                A_l = find_nearest_value(df, last_prior, max_days=7)

                if A_l is None or A_l <= 0:
                    prediction = last_value
                elif A_t is None:
                    prediction = last_value
                else:
                    ratio = A_t / A_l
                    if 0.5 <= ratio <= 2.0:
                        prediction = last_value * (1.0 + 0.5 * (ratio - 1.0))
                    else:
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

                # Fallback: parent long branch (prior-year anchor)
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