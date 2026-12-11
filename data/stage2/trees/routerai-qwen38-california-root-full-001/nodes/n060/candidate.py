"""
Damped OLS trend for short-lag influenza forecasting.

Mechanism:
1. Read history.csv and task.json. Sort by date. Filter rows with date <= issue_date.
2. Compute gap_days = (target_end_date - last_observation_date).days.
3. If gap_days <= 28: Use damped OLS trend on the last min(6, n) observations.
   - Compute x = (date - last_date).days / 7.0 for each of the last m rows.
   - Compute y = admissions for those rows.
   - OLS slope = sum((x-x_mean)*(y-y_mean)) / var_x (if var_x > 0 and finite).
   - prediction = last_val + 0.5 * slope * horizon_weeks, where horizon_weeks = max(0, gap_days/7).
   - If slope is non-finite or var_x <= 0, fall back to last_val.
4. If gap_days > 28: Use prior-year mean window (same as parent).
   - cand = target_end_date - 364 days.
   - Mean of admissions within ±14 days of cand.
   - Fallback: ±28 days mean, then overall median, then 0.
5. Clamp to [0, inf), ensure finite. Write to ./working/prediction.json.

Rationale:
The parent uses simple persistence (last value) for short-lag origins, which assumes
a flat admissions level over the forecast horizon. When the last several weeks show
consistent upward or downward movement, the damped OLS trend moves the point estimate
in the observed direction while the 0.5 shrinkage factor limits overshoot. This makes
short-lag predictions depend on each origin's recent trajectory rather than repeating
a static estimate.

Deviation from parent: Replaced the persistence forecast (last_val) in the short-lag
branch with a damped linear trend extrapolation. The long-lag branch is unchanged.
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
    issue_date = pd.Timestamp(task["issue_date"]) if "issue_date" in task else None

    # Read and sort history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter by issue_date if present
    if issue_date is not None:
        df = df[df["date"] <= issue_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_admissions = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Damped OLS trend branch
            m = min(6, len(df))
            recent = df.iloc[-m:].reset_index(drop=True)

            if m >= 2:
                x = ((recent["date"] - last_obs_date).dt.days / 7.0).values.astype(
                    float
                )
                y = recent["admissions"].values.astype(float)

                x_mean = np.mean(x)
                y_mean = np.mean(y)
                var_x = np.sum((x - x_mean) ** 2)

                if var_x > 0 and np.isfinite(var_x):
                    slope = np.sum((x - x_mean) * (y - y_mean)) / var_x
                else:
                    slope = 0.0

                horizon_weeks = max(0.0, gap_days / 7.0)

                if np.isfinite(slope):
                    prediction = last_obs_admissions + 0.5 * slope * horizon_weeks
                else:
                    prediction = last_obs_admissions
            else:
                # Only one observation available; use persistence
                prediction = last_obs_admissions
        else:
            # Seasonal branch: use prior-year mean window
            cand = target_end_date - pd.Timedelta(days=364)
            diff = (df["date"] - cand).abs()

            # Primary: mean of all observations within ±14 days of cand
            mask_14 = diff <= pd.Timedelta(days=14)
            if mask_14.any():
                prediction = float(df.loc[mask_14, "admissions"].mean())
            else:
                # Fallback 1: widen to ±28 days, take mean
                mask_28 = diff <= pd.Timedelta(days=28)
                if mask_28.any():
                    prediction = float(df.loc[mask_28, "admissions"].mean())
                else:
                    # Fallback 2: overall median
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
