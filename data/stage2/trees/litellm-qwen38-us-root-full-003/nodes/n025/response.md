

```python
"""
Long-lag damped ratio seasonal transfer for weekly US influenza hospital admissions.

Mechanism:
  - For short-lag origins (lag_days <= 100), retains the parent's lag-adaptive
    persistence-analogue blend.
  - For long-lag origins (lag_days > 100), computes a damped ratio scale factor:
    1. prior_ref: observation closest to (last_obs_date - 364 days).
    2. If prior_ref > 0 and within 21 days: ratio = persistence / prior_ref;
       damped = sqrt(ratio).
    3. annual: observation closest to (target_end_date - 364 days).
    4. ratio_forecast = damped * annual.
    5. forecast = 0.3 * persistence + 0.7 * ratio_forecast.

  Fallbacks:
    - If prior_ref is 0 or no observation within 21 days of the prior anchor,
      falls back to the parent's peak-based scale factor (clipped to [0.5, 2.0]).
    - If history has 0 rows, output 0.0.
    - Ensure output is finite and nonnegative.

  Rationale: Tail-of-season ratios (e.g., 2337/909 ≈ 2.57) overestimate the
  true seasonal scale (peak ratio ≈ 1.35). The sqrt damping (≈1.60) provides
  a more conservative and robust estimate than the raw ratio or peak-to-peak
  comparison.

  Deviation from plan: None. The implementation follows the selected direction
  exactly, using calendar dates for all lookups.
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
        # Long-lag branch: damped ratio seasonal transfer
        # Step 1: Find prior_ref = observation closest to (last_obs_date - 364 days)
        prior_anchor = last_obs_date - pd.Timedelta(days=364)
        prior_diffs = (df["date"] - prior_anchor).abs()
        prior_closest_idx = prior_diffs.idxmin()
        prior_ref = float(df.loc[prior_closest_idx, "admissions"])
        prior_ref_date = df.loc[prior_closest_idx, "date"]
        prior_ref_gap = abs((prior_ref_date - prior_anchor).days)

        # Step 2: Compute damped ratio
        if prior_ref > 0 and prior_ref_gap <= 21:
            ratio = persistence / prior_ref
            damped = math.sqrt(ratio)
        else:
            # Fallback: use parent's peak-based scale factor
            damped = None

        if damped is not None:
            # Main mechanism: ratio_forecast = damped * annual
            ratio_forecast = damped * annual
            forecast = 0.3 * persistence + 0.7 * ratio_forecast
        else:
            # Fallback to parent's peak-based scale factor
            n_recent = min(26, len(df))
            recent_df = df.iloc[-n_recent:]
            current_peak = float(recent_df["admissions"].max())
            current_peak_idx = recent_df["admissions"].idxmax()
            current_peak_date = df.loc[current_peak_idx, "date"]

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