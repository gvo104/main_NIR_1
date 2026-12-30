

```python
"""
Damped ratio-scaled seasonal forecast for long-lag origins, with persistence-seasonal blend for short-lag origins.

Mechanism:
1. Read target_end_date from task.json and history from history.csv (sorted by date).
2. Compute gap_days = (target_end_date - last_obs_date).days.
3. If gap_days < 100: use the parent's persistence-seasonal blend.
   - persistence_value = last observation
   - seasonal_value = row closest to (target_end_date - 364 days) within 21 days, else median
   - weight = max(0.0, 1.0 - gap_days / 90.0)
   - prediction = weight * persistence_value + (1.0 - weight) * seasonal_value
4. If gap_days >= 100: use damped ratio-scaled seasonal.
   (a) seasonal_value = row closest to (target_end_date - 364 days) within 21 days, else median
   (b) recent_avg = mean of last min(4, n) observations
   (c) lastyear_avg = mean of up to 4 observations closest to (last_obs_date - 364 days) within 21 days
       Fallback: if fewer than 2 such rows exist, ratio = 1.0 (no scaling)
   (d) ratio = recent_avg / lastyear_avg, clipped to [0.5, 2.0]
   (e) damped_ratio = 1.0 + 0.5 * (ratio - 1.0)
   (f) prediction = seasonal_value * damped_ratio
5. Safety: if not finite or negative, use median.

Applicability: In long-lag origins (gap >= 100 days), the last observation is stale and
the raw 1-year seasonal analogue may be biased if this year's flu intensity differs from
last year's. The damped ratio corrects for inter-annual intensity shifts by scaling the
seasonal analogue with a conservative (50% damped) ratio of recent to same-period-last-year
levels. In short-lag origins, the parent's smooth persistence-seasonal blend is used unchanged.

Note: The check input's simplified ratio (266/137) is a single-observation approximation.
The implementation follows the detailed instructions using 4-observation averages for both
numerator and denominator, yielding a consistent result (ratio clipped to 2.0, damped to 1.5,
prediction = 652 * 1.5 = 978 > 652).
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    # Fallback: insufficient history
    if n_rows < 5:
        prediction = float(df["admissions"].median())
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Compute gap_days
    last_obs_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_obs_date).days

    # Seasonal value: row closest to (target_end_date - 364 days)
    analogue_date = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - analogue_date).abs()
    closest_idx = date_diffs.idxmin()
    closest_date = df["date"].iloc[closest_idx]
    closest_diff_days = abs((closest_date - analogue_date).days)

    if closest_diff_days <= 21:
        seasonal_value = float(df["admissions"].iloc[closest_idx])
    else:
        seasonal_value = float(df["admissions"].median())

    if gap_days < 100:
        # Parent's logic: persistence-seasonal blend
        persistence_value = float(df["admissions"].iloc[-1])
        weight = max(0.0, 1.0 - gap_days / 90.0)
        prediction = weight * persistence_value + (1.0 - weight) * seasonal_value
    else:
        # Long-lag: damped ratio-scaled seasonal
        # (b) recent_avg = mean of last min(4, n) observations
        n_recent = min(4, n_rows)
        recent_avg = float(df["admissions"].iloc[-n_recent:].mean())

        # (c) Find up to 4 observations closest to (last_obs_date - 364 days) within 21 days
        lastyear_target = last_obs_date - pd.Timedelta(days=364)
        date_diffs_ly = (df["date"] - lastyear_target).abs()
        sorted_indices = date_diffs_ly.sort_values().index.tolist()

        candidates = []
        for idx in sorted_indices:
            diff_days = abs((df["date"].iloc[idx] - lastyear_target).days)
            if diff_days <= 21:
                candidates.append(idx)
            if len(candidates) >= 4:
                break

        if len(candidates) >= 2:
            lastyear_avg = float(df["admissions"].iloc[candidates].mean())
            if lastyear_avg > 0:
                ratio = recent_avg / lastyear_avg
            else:
                ratio = 1.0
        else:
            ratio = 1.0

        # (d) Clip ratio to [0.5, 2.0]
        ratio = max(0.5, min(2.0, ratio))

        # (e) Damped ratio
        damped_ratio = 1.0 + 0.5 * (ratio - 1.0)

        # (f) Prediction
        prediction = seasonal_value * damped_ratio

    # Safety check
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```