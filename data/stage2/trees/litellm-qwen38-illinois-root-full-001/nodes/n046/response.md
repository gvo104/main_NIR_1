

```python
#!/usr/bin/env python3
"""
Bounded seasonal-ratio persistence for short-lag forecasting of weekly Illinois
influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short-lag branch):
  - base = last observed admissions.
  - Compute target_prior_anchor = target_end_date - 364 days and
    base_prior_anchor = last_date - 364 days.
  - For each anchor, find the closest historical observation within 14 days
    (or within 21 days as fallback); on ties choose the earlier date.
  - If target_prior or base_prior is unavailable, or base_prior <= 0:
    fall back to persistence (or target_prior if base == 0 and target_prior > 0).
  - Otherwise compute ratio = target_prior / base_prior.
    If base == 0: forecast = target_prior if target_prior > 0 else 0.
    If ratio <= 1.0: forecast = base (persistence).
    If ratio > 1.0: forecast = base * min(ratio, 2.0).
- If lag_days > 28 (long-lag branch): Use the annual analogue with fallback chain
  (closest within ±7d, ±14d, prior-year same-month median, overall median).

This extends the parent's pure persistence in the short-lag branch with a
seasonal velocity signal: when the prior-year season was rising between the
base_prior week and the target_prior week, scale persistence up (capped at 2x)
to capture the expected rise. When the ratio is <= 1, persistence is preserved
to maintain robustness in flat or falling weeks.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_observation(df, anchor, primary_window=14, fallback_window=21):
    """Find the closest observation to anchor date.

    First try within primary_window days. If none, try within fallback_window days.
    On ties, choose the earlier date. Returns the admissions value or None.
    """
    diffs = (df["date"] - anchor).abs()

    # Primary: within primary_window days
    mask = diffs <= pd.Timedelta(days=primary_window)
    if mask.any():
        candidates = df[mask]
        candidate_diffs = (candidates["date"] - anchor).abs()
        min_diff = candidate_diffs.min()
        tied = candidates[candidate_diffs == min_diff]
        return float(tied["admissions"].iloc[0])

    # Fallback: within fallback_window days
    mask2 = diffs <= pd.Timedelta(days=fallback_window)
    if mask2.any():
        candidates = df[mask2]
        candidate_diffs = (candidates["date"] - anchor).abs()
        min_diff = candidate_diffs.min()
        tied = candidates[candidate_diffs == min_diff]
        return float(tied["admissions"].iloc[0])

    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: empty history
    if len(df) == 0:
        forecast = 0.0
    else:
        last_observed_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_observed_date).days

        if lag_days <= 28:
            # Short-lag branch: bounded seasonal-ratio persistence
            base = float(df["admissions"].iloc[-1])
            target_prior_anchor = target_end_date - pd.Timedelta(days=364)
            base_prior_anchor = last_observed_date - pd.Timedelta(days=364)

            target_prior = find_closest_observation(df, target_prior_anchor)
            base_prior = find_closest_observation(df, base_prior_anchor)

            if target_prior is None or base_prior is None or base_prior <= 0:
                # Fallback within short-lag branch
                if base == 0 and target_prior is not None and target_prior > 0:
                    forecast = target_prior
                else:
                    forecast = base
            else:
                ratio = target_prior / base_prior
                if base == 0:
                    forecast = target_prior if target_prior > 0 else 0.0
                elif ratio <= 1.0:
                    forecast = base
                else:
                    forecast = base * min(ratio, 2.0)
        else:
            # Long-lag branch: annual analogue logic (unchanged from parent)
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()

            forecast = None

            # Try ±7 days first
            mask_7 = date_diffs <= pd.Timedelta(days=7)
            if mask_7.any():
                candidates = df[mask_7]
                closest_idx = (candidates["date"] - anchor).abs().idxmin()
                forecast = float(df.loc[closest_idx, "admissions"])
            else:
                # Try ±14 days
                mask_14 = date_diffs <= pd.Timedelta(days=14)
                if mask_14.any():
                    candidates = df[mask_14]
                    closest_idx = (candidates["date"] - anchor).abs().idxmin()
                    forecast = float(df.loc[closest_idx, "admissions"])
                else:
                    # Fallback: median of observations in the same month of the prior year
                    target_month = target_end_date.month
                    prior_year = target_end_date.year - 1

                    month_mask = (df["date"].dt.month == target_month) & (
                        df["date"].dt.year == prior_year
                    )
                    if month_mask.any():
                        forecast = float(df.loc[month_mask, "admissions"].median())
                    else:
                        # Last resort: overall median
                        forecast = float(df["admissions"].median())

    # Replace non-finite values with 0, clamp to nonnegative
    if not np.isfinite(forecast):
        forecast = 0.0
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```