

```python
"""
52-week single-year seasonal analogue for long-lag origins in weekly Illinois
influenza hospital admissions forecasting.

Mechanism:
  - Compute target_lag_days = (target_end_date - last_observation_date).days.
  - If target_lag_days <= 28: use persistence (last observed value).
    Rationale: when the last observation is very recent, the current level
    is a much better predictor than a year-ago value.
  - If target_lag_days > 28: single-year 52-week seasonal analogue.
    1. Compute anchor = target_end_date - 364 days (exact 52-week offset,
       aligning to the Saturday weekly grid).
    2. Find the observation in history with the smallest absolute date
       difference to anchor.
    3. If the closest observation is within 7 days of anchor, use its value
       directly.
    4. If no observation within 7 days, expand search to 14 days and use
       the closest.
    5. If still no observation within 14 days, fall back to the median of
       all observations in the same calendar month as target_end_date.
    6. If history is empty, prediction = 0.

Rationale for deviation from parent:
  The parent averaged across k=1,2,3 years (±14-day windows), which mixes
  values from years with different peak timing and intensity, diluting the
  seasonal signal. Using the single closest observation at exactly 364 days
  (52 weeks) prior is a more precise seasonal match on the weekly grid,
  recovering the level seen in n004 (MAE 265.09) vs parent's 275.18.

Applicability:
  - Short-lag origins (lag ≤ 28 days): persistence captures the current level.
  - Long-lag origins (lag > 28 days): single-year 52-week analogue.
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

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28:
            # Persistence: use last observed value
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: single-year 52-week seasonal analogue
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()

            # Step 3: check if any observation within 7 days
            within_7 = date_diffs <= pd.Timedelta(days=7)
            if within_7.any():
                # Use the closest observation within 7 days
                idx = date_diffs[within_7].idxmin()
                prediction = float(df.loc[idx, "admissions"])
            else:
                # Step 4: expand to 14 days
                within_14 = date_diffs <= pd.Timedelta(days=14)
                if within_14.any():
                    # Use the closest observation within 14 days
                    idx = date_diffs[within_14].idxmin()
                    prediction = float(df.loc[idx, "admissions"])
                else:
                    # Step 5: fallback to same calendar month median
                    target_month = target_end_date.month
                    mask = df["date"].dt.month == target_month
                    if mask.sum() > 0:
                        prediction = float(df.loc[mask, "admissions"].median())
                    else:
                        # Final fallback: overall median
                        prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```