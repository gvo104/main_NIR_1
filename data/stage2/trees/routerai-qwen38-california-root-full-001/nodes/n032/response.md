```python
"""
Two-week recency-prior shrinkage for weekly CA influenza hospital admissions.

Mechanism:
- Read task.json for target_end_date and history.csv for observations.
- Compute lag_days = (target_end_date - last_observed_date).days.
- recent_level = median of the last min(2, n) admissions (captures current season level).
- prior_level = admissions value from the nearest observation within 14 days of
  (target_end_date - 364 days); if no such observation exists, fall back to recent_level.
- Blend weight w = 0.9 if lag_days <= 28 (short lag, trust recent more),
  else w = 0.7 (long lag, give more weight to prior-year seasonal signal).
- prediction = w * recent_level + (1 - w) * prior_level.

Applicability:
- Short-lag origins (<=28 days): the recent level is a strong anchor since the
  season is ongoing; the prior-year value adds seasonal context.
- Long-lag origins (>28 days): the last observation may be from a very different
  part of the season (e.g., spring when target is winter). The prior-year same-week
  value provides a seasonal baseline, while the recent level prevents the forecast
  from being dominated by a potentially mismatched prior-year value.

This approach avoids the parent's ratio-based extrapolation which can produce
values far outside the range of available evidence. The weighted blend is bounded
between the two inputs, guaranteeing the forecast stays within a reasonable range.

Deviation from planner: None. The implementation follows the specified formula exactly.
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

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_date).days

        # Recent level: median of last min(2, n) admissions
        recent_count = min(2, n)
        recent_level = float(df["admissions"].iloc[-recent_count:].median())

        # Prior-year same-week value
        prior_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - prior_date).abs()
        min_diff_pos = int(date_diffs.values.argmin())
        min_diff = date_diffs.iloc[min_diff_pos]

        if min_diff <= pd.Timedelta(days=14):
            prior_level = float(df["admissions"].iloc[min_diff_pos])
        else:
            prior_level = recent_level

        # Blend weight
        w = 0.9 if lag_days <= 28 else 0.7

        prediction = w * recent_level + (1.0 - w) * prior_level

    # Clamp to finite nonnegative
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```