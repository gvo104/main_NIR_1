

```python
"""
Peak-to-peak ratio seasonal transfer for weekly US influenza hospital admissions.

Mechanism:
  - For short-lag origins (lag_days <= 100), retains the parent's lag-adaptive
    persistence-analogue blend.
  - For long-lag origins (lag_days > 100), computes a peak-to-peak scale factor:
    1. current_peak = max of admissions in the last min(26, len(df)) rows.
    2. current_peak_date = date of that max.
    3. prior_center = current_peak_date - 364 days.
    4. prior_peak = max of admissions where date is within ±91 days of prior_center;
       if no rows in window, prior_peak = 0.
    5. If prior_peak > 0: scale = current_peak / prior_peak, clipped to [0.5, 2.0].
       Else scale = 1.0.
    6. annual = observation closest to (target_end_date - 364 days).
    7. forecast = 0.2 * persistence + 0.8 * (annual * scale).

  Fallbacks:
    - If history has 0 rows, output 0.0.
    - If annual is not finite, use persistence.
    - Ensure output is finite and nonnegative.

  Rationale: The peak-to-peak ratio is a more stable indicator of season-to-season
  magnitude than the tail-of-season damped ratio. Peaks are less sensitive to the
  exact timing of the season's end, so the scale factor derived from them should
  produce lower MAE on the 7 long-lag origins, recovering the ~236 MAE improvement
  seen in n011 over n025.

  Deviation from plan: None. The implementation follows the selected direction exactly.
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
        # Long-lag branch: peak-to-peak ratio seasonal transfer
        # Step 1: current_peak = max of admissions in the last min(26, len(df)) rows
        n_recent = min(26, len(df))
        recent_df = df.iloc[-n_recent:]
        current_peak = float(recent_df["admissions"].max())
        current_peak_idx = recent_df["admissions"].idxmax()
        current_peak_date = df.loc[current_peak_idx, "date"]

        # Step 2: prior_center = current_peak_date - 364 days
        prior_center = current_peak_date - pd.Timedelta(days=364)

        # Step 3: prior_peak = max of admissions where date is within ±91 days of prior_center
        window_start = prior_center - pd.Timedelta(days=91)
        window_end = prior_center + pd.Timedelta(days=91)
        prior_mask = (df["date"] >= window_start) & (df["date"] <= window_end)
        prior_df = df[prior_mask]

        if len(prior_df) > 0:
            prior_peak = float(prior_df["admissions"].max())
        else:
            prior_peak = 0.0

        # Step 4: Compute scale
        if prior_peak > 0:
            scale = current_peak / prior_peak
            scale = max(0.5, min(2.0, scale))
        else:
            scale = 1.0

        # Step 5: forecast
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