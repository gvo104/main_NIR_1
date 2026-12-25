

```python
#!/usr/bin/env python3
"""
Peak-ratio scaled anchor for stale origins in weekly NY influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute target_last_year = target_end_date - 364 days.
3. Compute anchor_val using center-weighted local seasonal anchor (window 28d, up to 5 rows, weights [3,2,2,1,1]).
4. Compute lag_days = (target_end_date - latest_date).days.
5. If lag_days <= 28 (fresh): use parent's ratio-adjusted anchor logic unchanged.
6. If lag_days > 28 (stale):
   a. Find recent_peak = max(admissions) in entire history; get its date.
   b. Find prior_peak = max(admissions) among rows dated on or before (recent_peak_date - 150 days).
   c. If prior_peak exists and > 0: peak_ratio = recent_peak / prior_peak, clipped to [0.25, 4.0].
      prediction = anchor_val * peak_ratio.
   d. Else (prior_peak missing or zero): prediction = anchor_val (parent fallback).
   e. If anchor_val is None: fall back to latest_val.
7. Clamp to finite nonnegative. Write prediction.json.

Rationale: When the target is far from the last observation (stale, lag>28d), the
relative peak intensity of the most recent completed flu season versus the prior
season signals the upcoming season's strength. Scaling the seasonal anchor by this
peak ratio should reduce error on the stale origins where the parent uses the
unadjusted anchor.

Deviation from parent: In the stale branch (lag_days > 28), instead of using the
unadjusted anchor, we scale it by the ratio of the most recent seasonal peak to
the prior seasonal peak, clipped to [0.25, 4.0].
"""

import json
import os
import math

import pandas as pd


def compute_weighted_anchor(df, target_last_year, window_days=28):
    """Compute weighted average of up to 5 rows closest to target_last_year within window.

    Returns None if no rows exist within the window.
    Returns the single value if only one row exists (parent behavior).
    """
    mask = (df["date"] - target_last_year).abs() <= pd.Timedelta(days=window_days)
    candidates = df[mask].copy()

    if len(candidates) == 0:
        return None

    if len(candidates) == 1:
        return float(candidates["admissions"].iloc[0])

    # Sort by absolute distance to target_last_year (closest first)
    candidates["dist"] = (candidates["date"] - target_last_year).abs()
    candidates = candidates.sort_values("dist").reset_index(drop=True)

    # Take up to 5 closest
    candidates = candidates.head(5)
    n_sel = len(candidates)

    # Assign weights: closest gets highest weight
    if n_sel == 5:
        weights = [3, 2, 2, 1, 1]
    elif n_sel == 4:
        weights = [3, 2, 2, 1]
    elif n_sel == 3:
        weights = [3, 2, 1]
    else:  # n_sel == 2
        weights = [2, 1]

    total_weight = sum(weights)
    anchor_val = (
        sum(w * v for w, v in zip(weights, candidates["admissions"].values))
        / total_weight
    )
    return float(anchor_val)


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Treat non-finite admissions as 0
        df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce").fillna(0)

        latest_date = df["date"].iloc[-1]
        latest_val = float(df["admissions"].iloc[-1])

        # lag_days: how far the latest observation is from target
        lag_days = (target_end_date - latest_date).days
        if lag_days < 0:
            lag_days = 0

        # Compute center-weighted anchor
        target_last_year = target_end_date - pd.Timedelta(days=364)
        anchor_val = compute_weighted_anchor(df, target_last_year, window_days=28)

        if lag_days > 28:
            # Stale: use peak-ratio scaled anchor
            if anchor_val is None:
                prediction = latest_val
            else:
                # Find recent peak (max admissions in entire history)
                peak_idx = df["admissions"].idxmax()
                recent_peak = float(df["admissions"].iloc[peak_idx])
                recent_peak_date = df["date"].iloc[peak_idx]

                # Find prior peak: max admissions among rows dated on or before
                # recent_peak_date - 150 days
                prior_cutoff = recent_peak_date - pd.Timedelta(days=150)
                prior_mask = df["date"] <= prior_cutoff
                prior_rows = df[prior_mask]

                if len(prior_rows) > 0:
                    prior_peak = float(prior_rows["admissions"].max())
                else:
                    prior_peak = None

                if prior_peak is not None and prior_peak > 0:
                    peak_ratio = recent_peak / prior_peak
                    peak_ratio = max(0.25, min(4.0, peak_ratio))
                    prediction = anchor_val * peak_ratio
                else:
                    # Fallback: prior_peak missing or zero, use anchor only
                    prediction = anchor_val
        else:
            # Fresh: parent's ratio-adjusted anchor logic
            latest_last_year = latest_date - pd.Timedelta(days=364)
            diffs2 = (df["date"] - latest_last_year).abs()
            idx_denom = diffs2.idxmin()
            min_diff2_days = diffs2.iloc[idx_denom].days

            if min_diff2_days <= 28:
                denom = float(df["admissions"].iloc[idx_denom])
            else:
                denom = 0.0

            if denom > 0:
                ratio = latest_val / denom
                ratio = max(0.25, min(4.0, ratio))
                base = anchor_val if anchor_val is not None else latest_val
                prediction = base * ratio
            else:
                # No valid denominator: fall back to anchor or latest
                prediction = anchor_val if anchor_val is not None else latest_val

    # Clamp to finite nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```