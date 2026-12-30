

```python
"""
Recent 6-week linear trend forecast for weekly Texas influenza hospital admissions.

Mechanism: Fit a least-squares linear trend (y = a + b*t) to the last 6 weekly
observations, then extrapolate to the target week using the calendar-aligned
horizon h. For long-lag scenarios (target more than 28 days beyond the last
observation), use a prior-year seasonal anchor or median fallback.

Applicability: Works for both short-lag (target within 28 days of last
observation) and long-lag (target beyond 28 days) forecast origins.

Note: The planner's check example reports slope b=41.857, but the correct
least-squares slope for the given values [2,79,46,63,95,182] at t=0..5 is
b=27.571. This implementation uses the standard OLS formula as specified in
the implementation instructions.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Only use observations published by issue_date (already guaranteed by input,
    # but also filter to target_end_date for safety)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if n < 6 or target_lag_days > 28:
            # Fallback branch
            if target_lag_days <= 28:
                # Short-lag fallback: mean of last 3 (or fewer if unavailable)
                k = min(3, n)
                prediction = float(df["admissions"].iloc[-k:].mean())
            else:
                # Long-lag fallback: nearest observation to target_end_date - 365d
                target_prior = target_end_date - pd.Timedelta(days=365)
                date_diffs = (df["date"] - target_prior).abs()
                min_diff_idx = date_diffs.idxmin()
                min_diff_days = int(date_diffs.loc[min_diff_idx].days)

                if min_diff_days <= 7:
                    prediction = float(df["admissions"].loc[min_diff_idx])
                else:
                    # No good prior-year anchor; use median of last 12 (or all)
                    k = min(12, n)
                    prediction = float(df["admissions"].iloc[-k:].median())
        else:
            # Main mechanism: 6-week linear trend extrapolation
            last6 = df["admissions"].iloc[-6:].values.astype(float)
            t = np.arange(6, dtype=float)

            # Ordinary least squares: y = a + b*t
            t_mean = t.mean()
            y_mean = last6.mean()
            ss_tt = np.sum((t - t_mean) ** 2)
            ss_ty = np.sum((t - t_mean) * (last6 - y_mean))

            if ss_tt == 0:
                # Degenerate case (shouldn't happen with t=0..5)
                prediction = max(0.0, float(y_mean))
            else:
                b = ss_ty / ss_tt
                a = y_mean - b * t_mean

                # Calendar-aligned horizon in weeks
                h = max(1, round(target_lag_days / 7))

                forecast = a + b * (5 + h)

                if not np.isfinite(forecast) or forecast < 0:
                    # Fallback to last fitted value, clipped
                    last_fit = a + b * 5
                    forecast = max(0.0, last_fit)

                prediction = max(0.0, float(forecast))

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```