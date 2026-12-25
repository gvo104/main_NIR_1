

```python
"""
Long-lag multi-year same-week average for weekly California influenza hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observation_date).days.
- If target_lag_days <= 28 (short-lag): prediction = last observation value (persistence).
- If target_lag_days > 28 (long-lag):
  a. Compute target day-of-year.
  b. For each row in history, compute calendar proximity using wrapped day-of-year difference:
     min(|doy_diff|, 365 - |doy_diff|).
  c. Select rows with proximity <= 7 days.
  d. If count >= 2: prediction = mean of selected admissions.
  e. If count == 1: prediction = that single value.
  f. If count == 0: fallback to day-of-year ±14 matching (single closest); if still none, overall mean.
- Fallback: empty history → 0.0.
- Enforce nonnegative and finite.

Applicability: For long-lag origins where the last observation is far from the target,
averaging the same calendar week across all available years reduces variance from
single-year outliers (e.g., an unusually mild or severe flu season). This provides a
more stable estimate when one year is atypical compared to the parent's single-point
seasonal anchor.

Deviation from parent: The long-lag branch now averages all observations within ±7 days
of the target's calendar week across all available years, rather than using only the
single closest observation to the 52-week-ago anchor. This smooths year-to-year noise
while still capturing the seasonal pattern.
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

    # Fallback: empty history
    if len(df) == 0:
        prediction = 0.0
    else:
        # Compute lag between last observation and target
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28:
            # Short-lag branch: persistence (last value)
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag branch: multi-year same-week average
            target_doy = target_end_date.dayofyear
            df_doy = df["date"].dt.dayofyear.values

            doy_diff = np.abs(df_doy - target_doy).astype(int)
            doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

            # Select rows with proximity <= 7 days
            mask_7 = doy_diff_wrapped <= 7
            count_7 = int(mask_7.sum())

            if count_7 >= 2:
                prediction = float(df.loc[mask_7, "admissions"].mean())
            elif count_7 == 1:
                prediction = float(df.loc[mask_7, "admissions"].iloc[0])
            else:
                # Fallback: day-of-year ±14 matching
                mask_14 = doy_diff_wrapped <= 14
                if mask_14.sum() > 0:
                    # Select the single closest match within ±14
                    indices_14 = np.where(mask_14)[0]
                    closest_local = np.argmin(doy_diff_wrapped[indices_14])
                    closest_idx = indices_14[closest_local]
                    prediction = float(df["admissions"].iloc[closest_idx])
                else:
                    prediction = float(df["admissions"].mean())

    # Enforce nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```