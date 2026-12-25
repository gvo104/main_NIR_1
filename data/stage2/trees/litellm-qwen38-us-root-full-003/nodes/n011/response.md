

```python
"""
Cross-season scale factor for long-lag forecast of weekly US influenza hospital admissions.

Mechanism:
  - For short-lag origins (lag_days <= 100), retains the parent's lag-adaptive
    persistence-analogue blend.
  - For long-lag origins (lag_days > 100), computes an annual analogue and
    applies a cross-season scale factor derived from comparing the current
    season's observed peak to the prior year's same-period peak.

  Long-lag branch:
    1. Annual analogue: observation closest to (target_end_date - 364 days).
    2. Current peak: max admissions in the most recent 26 weeks (rows) of history.
    3. Prior peak: max admissions in the 26-week (182-day) window centered on
       (current_peak_date - 364 days).
    4. scale = current_peak / prior_peak, clipped to [0.5, 2.0].
    5. scaled_analogue = analogue * scale.
    6. forecast = 0.2 * persistence + 0.8 * scaled_analogue.

  Fallbacks:
    - If prior_peak is 0 or the prior window has no observations, scale = 1.0
      (reduces to parent's behaviour).
    - If history has 0 rows, output 0.0.
    - Ensure output is finite and nonnegative.

  Deviation from plan: The plan specifies "most recent 26 weeks of history" for
  current peak. Since the data is weekly, we use the last 26 rows (or all rows
  if fewer than 26), which is equivalent to 26 weeks of observations.
"""

import json
import os
import math
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Edge case: no history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Persistence: last observed value
    persistence = float(df["admissions"].iloc[-1])
    last_obs_date = df["date"].iloc[-1]

    # Compute lag in days
    lag_days = (target_end_date - last_obs_date).days

    # Compute annual analogue: observation closest to (target_end_date - 364 days)
    anchor = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - anchor).abs()
    closest_idx = date_diffs.idxmin()
    annual = float(df.loc[closest_idx, "admissions"])

    if not math.isfinite(annual):
        annual = persistence

    if lag_days <= 100:
        # Parent's short-lag / mid-lag logic
        if lag_days <= 28:
            w_p = 1.0
        elif lag_days <= 178:
            w_p = 1.0 - (lag_days - 28) / 150.0 * 0.8
        else:
            w_p = 0.2
        w_p = max(0.0, min(1.0, w_p))
        forecast = w_p * persistence + (1.0 - w_p) * annual
    else:
        # Long-lag branch: cross-season scale factor

        # Current peak: max in most recent 26 weeks (rows) of history
        n_recent = min(26, len(df))
        recent_df = df.iloc[-n_recent:]
        current_peak = float(recent_df["admissions"].max())
        current_peak_idx = recent_df["admissions"].idxmax()
        current_peak_date = df.loc[current_peak_idx, "date"]

        # Prior year's peak: 26-week window centered on (current_peak_date - 364 days)
        prior_center = current_peak_date - pd.Timedelta(days=364)
        window_start = prior_center - pd.Timedelta(days=91)
        window_end = prior_center + pd.Timedelta(days=91)

        prior_mask = (df["date"] >= window_start) & (df["date"] <= window_end)
        prior_df = df[prior_mask]

        if len(prior_df) > 0:
            prior_peak = float(prior_df["admissions"].max())
            if prior_peak > 0:
                scale = current_peak / prior_peak
                scale = max(0.5, min(2.0, scale))
            else:
                scale = 1.0
        else:
            scale = 1.0

        scaled_analogue = annual * scale
        forecast = 0.2 * persistence + 0.8 * scaled_analogue

    # Ensure nonnegative and finite
    forecast = max(0.0, forecast)
    if not math.isfinite(forecast):
        forecast = persistence

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```