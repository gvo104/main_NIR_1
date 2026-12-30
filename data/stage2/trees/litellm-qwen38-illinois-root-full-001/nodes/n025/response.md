

```python
#!/usr/bin/env python3
"""
Damped last-two-delta trend for short-lag forecasting of weekly Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days > 28 (long-lag branch): use annual analogue logic from parent.
- If lag_days <= 28 (short-lag branch):
  - Let v be admissions sorted by date.
  - If fewer than 3 rows, forecast = last value.
  - persistence = last value.
  - If persistence >= 10, v[-1]-v[-2] > 0, and v[-2]-v[-3] > 0:
      d1 = v[-1] - v[-2]
      d2 = v[-2] - v[-3]
      step = 0.5 * min((d1+d2)/2, persistence)
      forecast = persistence + step
  - Else: forecast = persistence.
- Clamp to max(0, forecast). If history is empty, forecast = 0.0.

This captures onset acceleration in rising short-lag origins (e.g., early-season
surge) while the conditional fallback to persistence limits harm in flat or
declining weeks. The damping factor (0.5) and cap (persistence) prevent
over-extrapolation of short-term trends.
"""

import json
import os
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: empty history
    if len(df) == 0:
        forecast = 0.0
    else:
        last_observed_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_observed_date).days

        if lag_days <= 28:
            # Short-lag branch: damped last-two-delta trend
            v = df["admissions"].values

            if len(v) < 3:
                forecast = last_value
            else:
                persistence = float(v[-1])
                d1 = float(v[-1] - v[-2])
                d2 = float(v[-2] - v[-3])

                if persistence >= 10 and d1 > 0 and d2 > 0:
                    step = 0.5 * min((d1 + d2) / 2.0, persistence)
                    forecast = persistence + step
                else:
                    forecast = persistence
        else:
            # Long-lag branch: annual analogue logic (same as parent)
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()

            forecast = None

            # Try ±7 days first
            mask_7 = date_diffs <= pd.Timedelta(days=7)
            if mask_7.any():
                candidates = df[mask_7]
                closest_idx = (candidates["date"] - anchor).abs().idxmin()
                forecast = float(df.loc[closest_idx, "admissions"])
            else:
                # Try ±14 days
                mask_14 = date_diffs <= pd.Timedelta(days=14)
                if mask_14.any():
                    candidates = df[mask_14]
                    closest_idx = (candidates["date"] - anchor).abs().idxmin()
                    forecast = float(df.loc[closest_idx, "admissions"])
                else:
                    # Fallback: median of observations in the same month of the prior year
                    target_month = target_end_date.month
                    prior_year = target_end_date.year - 1

                    month_mask = (df["date"].dt.month == target_month) & (
                        df["date"].dt.year == prior_year
                    )
                    if month_mask.any():
                        forecast = float(df.loc[month_mask, "admissions"].median())
                    else:
                        # Last resort: overall median
                        forecast = float(df["admissions"].median())

    # Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```