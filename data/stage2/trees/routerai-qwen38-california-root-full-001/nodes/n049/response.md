```python
"""
Seasonal ratio scaling for long-lag origins.

Mechanism:
- Compute gap_days = (target_end_date - last_observation_date).days
- If gap_days <= 28: prediction = last_obs_val (pure persistence, same as parent).
- If gap_days > 28:
  1. Compute prior-year target (py_target):
     cand = target_end_date - 364 days
     Collect observations within 14 days of cand; if none, expand to 28 days;
     if still none, use overall median.
  2. Compute current seasonal level (cur_level):
     median of last min(6, n) observations.
  3. Compute prior seasonal level (prior_level):
     Find observations within 28 days of (last_obs_date - 364 days);
     if found, compute their median.
  4. If prior_level > 0:
     ratio = cur_level / prior_level, clamped to [0.5, 2.0]
     prediction = py_target * ratio
  5. If prior_level == 0 or no prior-season observations:
     prediction = py_target (fallback to parent behavior)
- Clip to [0, inf]; if not finite, set to 0.

Applicability: For short-lag origins, pure persistence is retained. For long-lag origins,
the seasonal ratio captures the intensity shift between the current and prior flu season.
If the current spring is running higher (or lower) than last year's spring, the upcoming
peak is likely to differ from last year's peak proportionally. The bounded ratio prevents
extreme extrapolation.

No material deviation from the planner direction.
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
            # Pure persistence: use last observation
            prediction = last_obs_val
        else:
            # Step 1: Compute prior-year target
            cand = target_end_date - pd.Timedelta(days=364)
            diff = (df["date"] - cand).abs()
            mask_14 = diff <= pd.Timedelta(days=14)

            if mask_14.any():
                py_target = float(df.loc[mask_14, "admissions"].median())
            else:
                mask_28 = diff <= pd.Timedelta(days=28)
                if mask_28.any():
                    py_target = float(df.loc[mask_28, "admissions"].median())
                else:
                    py_target = float(df["admissions"].median())

            # Step 2: Compute current seasonal level
            n = len(df)
            k = min(6, n)
            cur_level = float(df.iloc[-k:]["admissions"].median())

            # Step 3: Compute prior seasonal level
            prior_season_date = last_obs_date - pd.Timedelta(days=364)
            diff_prior = (df["date"] - prior_season_date).abs()
            mask_prior = diff_prior <= pd.Timedelta(days=28)

            if mask_prior.any():
                prior_level = float(df.loc[mask_prior, "admissions"].median())
            else:
                prior_level = 0.0

            # Step 4: Apply ratio
            if prior_level > 0:
                ratio = cur_level / prior_level
                ratio = max(0.5, min(2.0, ratio))
                prediction = py_target * ratio
            else:
                prediction = py_target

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