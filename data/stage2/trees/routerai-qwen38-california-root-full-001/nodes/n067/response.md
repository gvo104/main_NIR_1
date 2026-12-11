```python
"""
Clamped multiplicative seasonal ratio for long-lag weekly CA influenza hospital admissions.

Mechanism:
- Read task.json for target_end_date and history.csv for observations.
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28: prediction = median of last min(2, n) admissions (persistence).
- If lag_days > 28:
  (1) Find prior-year target: prior_date = target_end_date - 364 days; find nearest
      observation within 14 days. If not found, fall back to persistence.
  (2) Compute ratio: take the last min(8, n) observations; for each, find the prior-year
      observation at (date - 364 days) within 14 days. Where both exist and prior > 0,
      compute ratio_i = current_i / prior_i. If at least one valid ratio exists,
      scale = clip(median(ratios), 0.5, 2.0); otherwise scale = 1.0.
  (3) prediction = scale * prior_year_target_value. Clamp to max(0, prediction).

Applicability:
- Short-lag origins (<=28 days): persistence is appropriate as the season is ongoing.
- Long-lag origins (>28 days): the last observation is from a different season (e.g.,
  spring tail vs. winter target). An additive blend between values from different
  seasons is mechanistically mismatched. A multiplicative ratio captures relative
  seasonal intensity year-over-year and, when clamped to [0.5, 2.0], prevents
  extreme ratios while still adjusting the prior-year target for intensity changes.

Deviation from planner: None. Implementation follows the specified formula exactly.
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

        # Persistence: median of last min(2, n) admissions
        recent_count = min(2, n)
        persistence = float(df["admissions"].iloc[-recent_count:].median())

        if lag_days <= 28:
            prediction = persistence
        else:
            # Step 1: Find prior-year target value
            prior_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - prior_date).abs()
            min_diff_pos = int(date_diffs.values.argmin())
            min_diff = date_diffs.iloc[min_diff_pos]

            if min_diff <= pd.Timedelta(days=14):
                prior_year_target_value = float(df["admissions"].iloc[min_diff_pos])
            else:
                # Fall back to persistence
                prediction = persistence
                prediction = max(0.0, prediction)
                if not np.isfinite(prediction):
                    prediction = 0.0
                os.makedirs("./working", exist_ok=True)
                with open("./working/prediction.json", "w") as f:
                    json.dump({"prediction": prediction}, f)
                return

            # Step 2: Compute multiplicative ratio from last min(8, n) observations
            ratio_count = min(8, n)
            recent_obs = df.iloc[-ratio_count:]

            ratios = []
            for _, row in recent_obs.iterrows():
                obs_date = row["date"]
                current_val = float(row["admissions"])
                prior_obs_date = obs_date - pd.Timedelta(days=364)

                # Find nearest observation to prior_obs_date within 14 days
                diffs = (df["date"] - prior_obs_date).abs()
                pos = int(diffs.values.argmin())
                if diffs.iloc[pos] <= pd.Timedelta(days=14):
                    prior_val = float(df["admissions"].iloc[pos])
                    if prior_val > 0:
                        ratios.append(current_val / prior_val)

            if len(ratios) > 0:
                scale = float(np.clip(np.median(ratios), 0.5, 2.0))
            else:
                scale = 1.0

            # Step 3: Prediction
            prediction = scale * prior_year_target_value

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