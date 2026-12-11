```python
"""
Long-lag: nearest prior-year observation with damped YoY adjustment for weekly CA influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_observation_date).days
- If gap_days <= 28: linear trend extrapolation (retained from parent).
  Take last min(6, len(df)) rows, fit linear regression, extrapolate to target_end_date.
- If gap_days > 28 (long-lag branch):
  1. cand1 = target_end_date - 364 days. Find the single observation with date closest to cand1.
     Let v1 = its admissions value.
  2. cand2 = target_end_date - 728 days. Find the single observation closest to cand2.
     If found within 60 days and v2 > 0, compute ratio = v1 / v2;
     damped_ratio = 1.0 + 0.3 * (ratio - 1.0); prediction = v1 * damped_ratio.
     If cand2 not found within 60 days or v2 == 0, prediction = v1.
  3. If no observation within 60 days of cand1, fall back to median of all observations
     within +/-28d of cand1; if still none, overall median.
- Clamp to max(0, prediction). Ensure finite.

Applicability: For long-lag origins (gap > 28 days), the single nearest prior-year observation
is more precisely seasonally aligned than a window median, which can mix observations from
different phases of the seasonal curve. The damped YoY ratio captures whether flu intensity
is trending up or down year-over-year, improving the baseline when a two-year anchor exists.

Deviation from direction: The short-lag branch (gap <= 28) retains the parent's linear trend
extrapolation rather than the direction's simpler persistence, as the parent's mechanism is
already validated across all 35 origins and provides better signal during rising/falling phases.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        last_obs_val = float(df.iloc[-1]["admissions"])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Linear trend extrapolation (from parent)
            n_window = min(6, len(df))
            if n_window < 2:
                prediction = last_obs_val
            else:
                window = df.iloc[-n_window:].reset_index(drop=True)
                x = np.arange(n_window, dtype=np.float64)
                y = window["admissions"].values.astype(np.float64)
                first_selected_date = window.iloc[0]["date"]

                slope, intercept = np.polyfit(x, y, 1)
                x_target = (target_end_date - first_selected_date).days / 7.0
                prediction = slope * x_target + intercept
                prediction = max(0.0, prediction)
        else:
            # Long-lag: nearest prior-year observation with damped YoY adjustment
            cand1 = target_end_date - pd.Timedelta(days=364)

            # Find single observation closest to cand1
            diff1 = (df["date"] - cand1).abs()
            idx1 = diff1.idxmin()
            min_diff1 = diff1.loc[idx1]

            if min_diff1 <= pd.Timedelta(days=60):
                v1 = float(df.loc[idx1, "admissions"])

                # Try to find cand2 (two years ago) for damped YoY adjustment
                cand2 = target_end_date - pd.Timedelta(days=728)
                diff2 = (df["date"] - cand2).abs()
                idx2 = diff2.idxmin()
                min_diff2 = diff2.loc[idx2]

                if min_diff2 <= pd.Timedelta(days=60):
                    v2 = float(df.loc[idx2, "admissions"])
                    if v2 > 0:
                        ratio = v1 / v2
                        damped_ratio = 1.0 + 0.3 * (ratio - 1.0)
                        prediction = v1 * damped_ratio
                    else:
                        prediction = v1
                else:
                    # No reliable two-year anchor; use v1 directly
                    prediction = v1
            else:
                # Fallback: no observation within 60 days of cand1
                # Try median of observations within +/-28d of cand1
                mask_28 = (df["date"] - cand1).abs() <= pd.Timedelta(days=28)
                if mask_28.any():
                    prediction = float(df.loc[mask_28, "admissions"].median())
                else:
                    # Final fallback: overall median
                    prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```