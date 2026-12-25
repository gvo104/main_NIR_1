

```python
"""
Seasonal ratio projection for short-lag origins.

Mechanism:
  1. Compute target_lag_days = (target_end_date - last_obs_date).days.
  2. Short-lag branch (target_lag_days <= 21):
     a. Compute trend_persistence:
        - Take the last min(6, len(df)) observations.
        - Fit y = a + b*x via numpy.polyfit where x[i] = i - (n-1)
          (last obs has x=0, oldest in window has x=-(n-1)).
        - Extrapolate to x_future = target_lag_days / 7.0 for trend_pred.
        - trend_persistence = 0.5 * trend_pred + 0.5 * last_obs.
     b. Compute seasonal ratio projection:
        - Find observation closest to (last_obs_date - 364 days) within 4 days; call it prev_current.
        - Find observation closest to (target_end_date - 364 days) within 4 days; call it prev_target.
        - If both found and prev_current > 0:
            ratio = prev_target / prev_current
            ratio_pred = last_obs * ratio
        - Otherwise: ratio_pred is not available.
     c. If ratio_pred is available:
        forecast = 0.5 * ratio_pred + 0.5 * trend_persistence
        Otherwise (fallback):
        forecast = trend_persistence
     d. Clip to max(0, forecast).
     Fallback: if fewer than 3 observations, use last_obs directly.
  3. Long-lag branch (target_lag_days > 21):
     - Multi-year seasonal mean: anchor at target_end_date - 364*k for k=1,2,...
       collect matches within 4 days, average them.
     - Fallback: 1 match use it; 0 matches use median of history.
  4. Ensure forecast is finite and nonnegative.

Applicability:
  The ratio of last year's target-week value to last year's current-week value
  captures the typical seasonal evolution shape (convex acceleration or concave
  deceleration). Scaling the current observation by this ratio projects forward
  using the actual seasonal curvature rather than assuming constant linear
  velocity, which should improve accuracy during non-linear seasonal phases.

  For example, if last year went from 2776 to 4387 over 2 weeks (ratio ~1.58),
  and this year's current value is 2516, the ratio projection gives 2516*1.58
  ~ 3975, which better captures the convex growth than a linear extrapolation.

Deviation note:
  Uses exactly 364 days (52 weeks) to align to the same day-of-week in the
  prior year. Search tolerance is 4 days to handle minor date misalignments.
  The long-lag branch is unchanged from the parent.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        forecast = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 21:
            # Short-lag branch: seasonal ratio projection + trend persistence
            n_points = min(6, len(df))
            recent = df.iloc[-n_points:].reset_index(drop=True)

            if len(recent) < 3:
                # Fallback: use last observation directly
                forecast = float(recent["admissions"].iloc[-1])
            else:
                # --- Trend persistence (same 6-point linear fit as parent) ---
                x = np.arange(n_points, dtype=float) - (n_points - 1)
                y = recent["admissions"].values.astype(float)

                # Fit linear: y = a + b*x
                coeffs = np.polyfit(x, y, 1)  # returns [b, a]
                b, a = coeffs[0], coeffs[1]

                # Extrapolate to x_future = target_lag_days / 7.0
                x_future = target_lag_days / 7.0
                trend_pred = a + b * x_future

                # Last observed value
                last_obs = float(recent["admissions"].iloc[-1])

                # Trend persistence blend
                trend_persistence = 0.5 * trend_pred + 0.5 * last_obs

                # --- Seasonal ratio projection ---
                # Find prev_current: observation closest to (last_obs_date - 364 days)
                prev_current_anchor = last_obs_date - timedelta(days=364)
                prev_current_anchor_ts = pd.Timestamp(prev_current_anchor)
                diffs_pc = (df["date"] - prev_current_anchor_ts).abs()
                closest_pc_idx = diffs_pc.idxmin()
                diff_pc_days = diffs_pc.iloc[closest_pc_idx].days

                # Find prev_target: observation closest to (target_end_date - 364 days)
                prev_target_anchor = target_end_date - timedelta(days=364)
                prev_target_anchor_ts = pd.Timestamp(prev_target_anchor)
                diffs_pt = (df["date"] - prev_target_anchor_ts).abs()
                closest_pt_idx = diffs_pt.idxmin()
                diff_pt_days = diffs_pt.iloc[closest_pt_idx].days

                # Check if both prior-year observations are available
                if diff_pc_days <= 4 and diff_pt_days <= 4:
                    prev_current_val = float(df["admissions"].iloc[closest_pc_idx])
                    prev_target_val = float(df["admissions"].iloc[closest_pt_idx])

                    if prev_current_val > 0:
                        ratio = prev_target_val / prev_current_val
                        ratio_pred = last_obs * ratio
                        forecast = 0.5 * ratio_pred + 0.5 * trend_persistence
                    else:
                        # prev_current == 0: fallback to trend_persistence
                        forecast = trend_persistence
                else:
                    # Either prior-year observation missing: fallback
                    forecast = trend_persistence

                forecast = max(0.0, float(forecast))
        else:
            # Long-lag branch: multi-year seasonal mean (unchanged from parent)
            first_date = df["date"].iloc[0]

            matches = []
            k = 1
            while True:
                anchor = target_end_date - timedelta(days=364 * k)
                anchor_ts = pd.Timestamp(anchor)

                # Stop when anchor is before the first available observation
                if anchor_ts < first_date:
                    break

                # Find the observation closest to the anchor
                diffs = (df["date"] - anchor_ts).abs()
                closest_idx = diffs.idxmin()
                diff_days = diffs.iloc[closest_idx].days

                if diff_days <= 4:
                    matches.append(float(df["admissions"].iloc[closest_idx]))

                k += 1

            # Determine forecast based on number of matches
            if len(matches) >= 2:
                forecast = float(np.mean(matches))
            elif len(matches) == 1:
                forecast = float(matches[0])
            else:
                forecast = float(df["admissions"].median())

    # Ensure finite and nonnegative
    forecast = max(0.0, forecast)
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```