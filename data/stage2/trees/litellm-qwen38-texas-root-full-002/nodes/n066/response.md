

```python
"""
Seasonal ratio (multiplicative YoY adjustment) for weekly Texas influenza hospital admissions.

Mechanism:
1. Compute prior_year_target = target_end_date - 365 days.
2. Find prior-year target value: median of admissions for observations within ±14 days
   of prior_year_target. If none found, fallback to median of last min(12, n) observations.
3. Compute YoY ratios: take the last min(8, n) observations. For each, find the
   observation within ±7 days of (obs_date - 365). If found and > 0, record
   ratio = current_admissions / prior_year_admissions.
4. If at least 3 valid ratios exist: forecast = prior_year_target_value * median(ratios).
   Otherwise: forecast = prior_year_target_value (plain seasonal naive).
5. If prior_year_target_value was unavailable, use median of last min(12, n) as base,
   and multiply by median ratio if available.

This adapts the seasonal forecast to whether the current season is running hotter
or cooler than last year by scaling the prior-year value with the observed YoY
intensity ratio. Expected to improve MAE on short-lag origins where recent data
reveals a level shift relative to the prior year.

Applicability: Works for all forecast origins. The ratio mechanism is most beneficial
when recent observations clearly show a different seasonal level than the prior year.
"""

import json
import math
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to observations available by target_end_date
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Step 2: Compute prior-year target date
        prior_year_target = target_end_date - pd.Timedelta(days=365)

        # Step 3: Find prior-year target value (median of obs within ±14 days)
        date_diffs = (df["date"] - prior_year_target).abs()
        mask = date_diffs <= pd.Timedelta(days=14)
        W = df[mask]

        prior_year_available = len(W) >= 1

        if prior_year_available:
            prior_year_target_value = float(W["admissions"].median())
        else:
            k = min(12, n)
            prior_year_target_value = float(df["admissions"].iloc[-k:].median())

        # Step 4: Compute YoY ratios from last min(8, n) observations
        k_recent = min(8, n)
        recent = df.iloc[-k_recent:].reset_index(drop=True)

        ratios = []
        for i in range(len(recent)):
            obs_date = recent.loc[i, "date"]
            obs_adm = recent.loc[i, "admissions"]
            prior_date = obs_date - pd.Timedelta(days=365)

            # Find observation within ±7 days of prior_date
            diff = (df["date"] - prior_date).abs()
            mask_r = diff <= pd.Timedelta(days=7)
            candidates = df[mask_r]

            if len(candidates) >= 1:
                # Use the closest observation
                closest_idx = (candidates["date"] - prior_date).abs().idxmin()
                prior_adm = float(candidates.loc[closest_idx, "admissions"])
                if prior_adm > 0:
                    ratios.append(obs_adm / prior_adm)

        # Steps 5-7: Compute forecast
        if len(ratios) >= 3:
            median_ratio = float(np.median(ratios))
            prediction = prior_year_target_value * median_ratio
        else:
            # Fallback: plain seasonal naive (no ratio adjustment)
            prediction = prior_year_target_value

    # Step 8: Ensure prediction is finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```