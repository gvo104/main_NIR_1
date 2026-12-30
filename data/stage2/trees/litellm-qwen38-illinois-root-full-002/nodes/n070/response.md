

```python
"""
Seasonal Peak Ratio Scaling for Long-Lag weekly Illinois influenza hospital admissions.

Mechanism:
- For target_lag_days <= 30 (short lag):
  1. Find analogue_at_target: admissions of the row closest to (target_end_date - 365 days)
  2. Find analogue_at_last: admissions of the row closest to (last_date - 365 days)
  3. If either is None or analogue_at_last <= 5, fall back to last_obs (persistence)
  4. Otherwise compute ratio = analogue_at_target / analogue_at_last
  5. Compute trend: find the observation closest to (last_date - 28 days); call its value obs_4w.
     If n >= 5, trend = (last_obs - obs_4w) / 4.0. If n < 5, set trend = 0.
  6. Determine weight:
     - If (trend > 2 and ratio > 1.1) or (trend < -2 and ratio < 0.9): weight = 0.65
       (trend and ratio agree in direction → higher confidence in seasonal signal)
     - Elif (trend > 2 and ratio < 0.9) or (trend < -2 and ratio > 1.1): weight = 0.35
       (trend and ratio disagree → dampen the seasonal signal)
     - Else: weight = 0.5 (neutral)
  7. prediction = last_obs * (1.0 + weight * (ratio - 1.0))

- For target_lag_days > 30 (long lag):
  1. Find analogue_at_target: admissions of the row closest to (target_end_date - 365 days)
  2. Current season window: rows with date >= (last_date - 200 days) and date <= last_date
  3. Prior season window: rows with date >= (last_date - 565 days) and date < (last_date - 200 days)
  4. peak_current = max(admissions) in current season window
  5. peak_prior = max(admissions) in prior season window
  6. If peak_prior > 5 and peak_current > 5:
     scale = peak_current / peak_prior
     prediction = analogue_at_target * scale
  7. Fallback: if peak_prior <= 5 or either window is empty, prediction = analogue_at_target
  8. If analogue_at_target is None, prediction = last_obs

- Clamp to max(0, prediction); if not finite, set 0.

Rationale: For long-lag origins where the last observation is far from the target,
the raw annual analogue may come from a season with different intensity. Scaling by
the ratio of current-season peak to prior-season peak adapts the seasonal level
to the observed intensity of the ongoing season. For example, if the current season
peaks at 216 while the prior season peaked at 120, the scale factor of 1.8 would
adjust a prior-year November value of 72 to approximately 130, better reflecting
the stronger current season.

Check trace (control input):
  target_end_date=2024-11-16, last_date=2024-04-27, last_obs=86, lag=203 days
  → long-lag branch
  analogue_target_date = 2024-11-16 - 365d = 2023-11-16 → closest row 2023-11-18 → 72
  current_start = 2024-04-27 - 200d = 2023-10-10
  current_window: rows 2023-10-10..2024-04-27, peak_current >= 216
  prior_start = 2024-04-27 - 565d = 2022-10-08
  prior_window: rows 2022-10-08..2023-10-09, peak_prior = some value > 5
  scale = peak_current / peak_prior > 1 (since 2024 season is stronger)
  prediction = 72 * scale > 72 ✓
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])

    target_lag_days = (target_end_date - last_date).days

    def find_analogue(target_date):
        """Return the admission value of the observation closest to target_date.
        Returns None if df is empty."""
        if len(df) == 0:
            return None
        date_diffs = (df["date"] - target_date).abs()
        idx = date_diffs.idxmin()
        return float(df["admissions"].iloc[idx])

    if target_lag_days <= 30:
        # Short lag: trend-confirmed adaptive damping
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_last_date = last_date - pd.Timedelta(days=365)

        analogue_at_target = find_analogue(analogue_target_date)
        analogue_at_last = find_analogue(analogue_last_date)

        if analogue_at_target is None or analogue_at_last is None:
            # Fallback: no rows available for analogue lookup
            prediction = last_obs
        elif analogue_at_last <= 5:
            # Small/zero denominator: persistence fallback
            prediction = last_obs
        else:
            ratio = analogue_at_target / analogue_at_last

            # Compute 4-week trend
            trend_target_date = last_date - pd.Timedelta(days=28)
            date_diffs = (df["date"] - trend_target_date).abs()
            idx_4w = date_diffs.idxmin()
            obs_4w = float(df["admissions"].iloc[idx_4w])

            if n >= 5:
                trend = (last_obs - obs_4w) / 4.0
            else:
                trend = 0.0

            # Determine adaptive weight
            if (trend > 2 and ratio > 1.1) or (trend < -2 and ratio < 0.9):
                weight = 0.65
            elif (trend > 2 and ratio < 0.9) or (trend < -2 and ratio > 1.1):
                weight = 0.35
            else:
                weight = 0.5

            prediction = last_obs * (1.0 + weight * (ratio - 1.0))
    else:
        # Long lag (> 30 days): seasonal peak ratio scaling
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_at_target = find_analogue(analogue_target_date)

        if analogue_at_target is None:
            prediction = last_obs
        else:
            # Current season window: date >= (last_date - 200 days) and date <= last_date
            current_start = last_date - pd.Timedelta(days=200)
            current_mask = (df["date"] >= current_start) & (df["date"] <= last_date)
            current_window = df[current_mask]

            # Prior season window: date >= (last_date - 565 days) and date < (last_date - 200 days)
            prior_start = last_date - pd.Timedelta(days=565)
            prior_end = last_date - pd.Timedelta(days=200)
            prior_mask = (df["date"] >= prior_start) & (df["date"] < prior_end)
            prior_window = df[prior_mask]

            if len(current_window) > 0 and len(prior_window) > 0:
                peak_current = float(current_window["admissions"].max())
                peak_prior = float(prior_window["admissions"].max())

                if peak_prior > 5 and peak_current > 5:
                    scale = peak_current / peak_prior
                    prediction = analogue_at_target * scale
                else:
                    prediction = analogue_at_target
            else:
                # Fallback: one or both windows empty
                prediction = analogue_at_target

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```