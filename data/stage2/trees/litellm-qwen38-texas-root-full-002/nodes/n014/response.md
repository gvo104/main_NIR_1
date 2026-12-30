

```python
"""
Smoothed seasonal ratio forecast for weekly Texas influenza hospital admissions.

Mechanism:
1. Compute the prior-year target date (target_end_date - 365 days) and find the
   closest observation within 14 days; call its value S (seasonal anchor).
2. If the gap between the last observation and target_end_date is <= 42 days
   (short-lag case), compute a smoothed ratio R from the last min(4, n)
   observations and their prior-year equivalents. If at least 2 prior-year
   equivalents are found and R is in [0.1, 10], forecast = S * R.
   Otherwise fall back to S.
3. If the gap is > 42 days (long-lag case), forecast = S (plain seasonal naive).

Rationale: The parent (seasonal naive, MAE 470.77) uses only the prior-year
target value and discards the recent level. When the current season is running
above or below last year, the raw seasonal naive is biased. The ratio of recent
weeks to their prior-year equivalents captures this season-to-season level shift
and corrects the forecast accordingly.

Deviation: None from the stated direction. All steps follow the implementation
instructions exactly.
"""

import json
import math
import os

import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to observations available by target_end_date (no future data)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Step 2: Compute prior-year target value S
        prior_year_target = target_end_date - pd.Timedelta(days=365)

        date_diffs = (df["date"] - prior_year_target).abs()
        min_diff_idx = date_diffs.idxmin()
        min_diff_days = int(date_diffs.loc[min_diff_idx].days)

        if min_diff_days <= 14:
            S = float(df["admissions"].loc[min_diff_idx])
        else:
            # Fallback: median of last min(12, n) observations
            k = min(12, n)
            S = float(df["admissions"].iloc[-k:].median())

        # Step 3: Compute lag_days
        last_obs_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_obs_date).days

        # Step 4: If lag_days <= 42, compute smoothed ratio
        if lag_days <= 42:
            # Take the last min(4, n) observations
            k = min(4, n)
            recent = df.iloc[-k:]

            current_values = []
            prior_year_values = []

            for _, row in recent.iterrows():
                obs_date = row["date"]
                obs_value = float(row["admissions"])
                current_values.append(obs_value)

                # Find closest observation to (obs_date - 365 days) within 14 days
                py_date = obs_date - pd.Timedelta(days=365)
                diffs = (df["date"] - py_date).abs()
                idx = diffs.idxmin()
                diff_days = int(diffs.loc[idx].days)

                if diff_days <= 14:
                    prior_year_values.append(float(df["admissions"].loc[idx]))

            # If at least 2 prior-year equivalents found, compute ratio
            if len(prior_year_values) >= 2:
                mean_current = sum(current_values) / len(current_values)
                mean_prior = sum(prior_year_values) / len(prior_year_values)

                if mean_prior > 0:
                    R = mean_current / mean_prior
                    if math.isfinite(R) and 0.1 <= R <= 10.0:
                        prediction = S * R
                    else:
                        prediction = S
                else:
                    prediction = S
            else:
                # Fewer than 2 prior-year equivalents found; fall back to S
                prediction = S
        else:
            # Step 5: If lag_days > 42, use S (seasonal naive)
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