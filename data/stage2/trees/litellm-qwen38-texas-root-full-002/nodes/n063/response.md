

```python
"""
Geometric mean of last 2 ratios for short-lag weekly Texas influenza hospital admissions forecast.

Mechanism:
1. Compute S (seasonal anchor): the observation closest to (target_end_date - 365 days)
   within 14 days, tie-breaking to the earlier date. If none found, S = median of
   the last min(12, n) observations.
2. Compute lag_days = (target_end_date - last_obs_date).days.
3. If lag_days <= 42 (short-lag):
   - Take the last min(4, n) observations.
   - For each, find the closest observation to (obs_date - 365 days) within 14 days.
     If found with prior value p > 0, compute r = v/p.
   - Collect valid ratios in chronological order.
   - If >= 2 valid ratios: take the last 2 (most recent), compute r0 = sqrt(r_{n-1} * r_n)
     (geometric mean). R = 1 + 0.6*(r0 - 1), clip R to [0.25, 4]. Prediction = S * R.
   - If exactly 1 valid ratio: R = 1 + 0.6*(r - 1), clip to [0.25, 4]. Prediction = S * R.
   - If 0 valid ratios: Prediction = S.
4. If lag_days > 42 (long-lag): use the parent's shrunk median ratio approach:
   - Take last min(4, n) observations, compute valid ratios as above.
   - If >= 2 valid ratios: r0 = median(ratios), R = 1 + 0.6*(r0 - 1), clip [0.25, 4].
     Prediction = S * R.
   - Otherwise: Prediction = S.

Deviation from parent: In the short-lag case, instead of using the median of all valid
ratios, we use the geometric mean of only the two most recent valid ratios. This makes
the estimate more responsive to recent acceleration or deceleration in the season while
remaining stable (geometric mean is less sensitive to a single outlier than arithmetic
mean). The long-lag case retains the parent's median-of-ratios approach.
"""

import json
import math
import os

import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to observations available by issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Step 1: Compute S (seasonal anchor)
        prior_year_target = target_end_date - pd.Timedelta(days=365)

        date_diffs = (df["date"] - prior_year_target).abs()
        min_diff = date_diffs.min()
        min_diff_days = int(min_diff.days)

        if min_diff_days <= 14:
            # Find all observations at minimum distance, tie-break to earlier date
            candidates = df[date_diffs == min_diff]
            S = float(candidates.sort_values("date").iloc[0]["admissions"])
        else:
            # Fallback: median of last min(12, n) observations
            k = min(12, n)
            S = float(df["admissions"].iloc[-k:].median())

        # Step 2: Compute lag_days
        last_obs_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_obs_date).days

        # Step 3: Branch on lag
        if lag_days <= 42:
            # Short-lag: geometric mean of last 2 valid ratios
            k = min(4, n)
            recent = df.iloc[-k:]

            ratios = []

            for _, row in recent.iterrows():
                obs_date = row["date"]
                obs_value = float(row["admissions"])

                # Find closest observation to (obs_date - 365 days) within 14 days
                py_date = obs_date - pd.Timedelta(days=365)
                diffs = (df["date"] - py_date).abs()
                min_d = diffs.min()
                min_d_days = int(min_d.days)

                if min_d_days <= 14:
                    candidates = df[diffs == min_d]
                    prior_val = float(
                        candidates.sort_values("date").iloc[0]["admissions"]
                    )
                    if prior_val > 0:
                        ratios.append(obs_value / prior_val)

            if len(ratios) >= 2:
                # Geometric mean of the last 2 (most recent) valid ratios
                r0 = math.sqrt(ratios[-2] * ratios[-1])
                R = 1.0 + 0.6 * (r0 - 1.0)
                R = max(0.25, min(4.0, R))
                prediction = S * R
            elif len(ratios) == 1:
                R = 1.0 + 0.6 * (ratios[0] - 1.0)
                R = max(0.25, min(4.0, R))
                prediction = S * R
            else:
                prediction = S
        else:
            # Long-lag: same as parent (shrunk median ratio)
            k = min(4, n)
            recent = df.iloc[-k:]

            ratios = []

            for _, row in recent.iterrows():
                obs_date = row["date"]
                obs_value = float(row["admissions"])

                py_date = obs_date - pd.Timedelta(days=365)
                diffs = (df["date"] - py_date).abs()
                min_d = diffs.min()
                min_d_days = int(min_d.days)

                if min_d_days <= 14:
                    candidates = df[diffs == min_d]
                    prior_val = float(
                        candidates.sort_values("date").iloc[0]["admissions"]
                    )
                    if prior_val > 0:
                        ratios.append(obs_value / prior_val)

            if len(ratios) >= 2:
                r0 = float(pd.Series(ratios).median())
                R = 1.0 + 0.6 * (r0 - 1.0)
                R = max(0.25, min(4.0, R))
                prediction = S * R
            else:
                prediction = S

    # Final safety: ensure finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```