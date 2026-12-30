"""
Robust short-lag seasonal ratio forecast for weekly Texas influenza hospital admissions.

Mechanism:
1. Compute S (seasonal anchor): the observation closest to (target_end_date - 365 days)
   within 14 days, tie-breaking to the earlier date. If none found, S = median of
   the last min(12, n) observations.
2. If the gap between the last observation and target_end_date is <= 42 days
   (short-lag case), compute a robust ratio R from the last min(4, n) observations
   and their prior-year equivalents:
   - For each recent observation (d, v), find the closest observation to (d - 365 days)
     within 14 days. If found with prior value p > 0, compute r = v/p.
   - If at least 2 valid ratios exist: r0 = median(r), R = 1 + 0.6*(r0 - 1),
     clip R to [0.25, 4]. Prediction = S * R.
   - Otherwise, prediction = S.
3. If the gap is > 42 days (long-lag case), prediction = S (seasonal naive).

Deviation from parent: Instead of using the mean ratio (mean_current / mean_prior),
this uses the median of individual ratios shrunk toward 1 with a shrinkage factor
of 0.6 and clipped to [0.25, 4]. This is more robust to isolated high or zero weeks
that can distort the mean ratio, reducing short-lag MAE when weekly admissions are noisy.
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

        # Step 3: If lag_days <= 42, compute robust shrunk median ratio
        if lag_days <= 42:
            # Take the last min(4, n) observations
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

            # If at least 2 valid ratios exist, compute shrunk median ratio
            if len(ratios) >= 2:
                r0 = float(pd.Series(ratios).median())
                R = 1.0 + 0.6 * (r0 - 1.0)
                R = max(0.25, min(4.0, R))
                prediction = S * R
            else:
                prediction = S
        else:
            # Long-lag case: use S (seasonal naive)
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
