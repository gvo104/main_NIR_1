```python
"""
Seasonal ratio with level scaling for short-lag origins, seasonal-naive for long-lag.

Mechanism:
  1. Read task.json and history.csv. Parse dates and admissions.
  2. Filter to rows with finite admissions and date <= min(issue_date, target_end_date).
  3. Sort by date. If no rows remain, write 0.0.
  4. Compute lag_days = (target_end_date - last_date).days.
  5. If lag_days <= 120 (short-lag):
     a. Find the observation in history closest to (target_end_date - 364 days) within
        a 14-day window; call it prior_target.
     b. For the last up-to-4 observations, find each one's prior-year counterpart
        (date - 364d within 14 days). Compute the ratio current/prior for each pair
        where prior > 0.
     c. If prior_target is found AND at least one valid ratio exists:
        scale_factor = mean(valid ratios); pred = prior_target * scale_factor.
     d. Fallback: if no prior_target found or no valid ratios, use damped momentum:
        last + 0.5*(last - prev).
  6. If lag_days > 120: use seasonal-naive (nearest to target-364d within 14 days,
     else last_val).
  7. Clamp to >= 0, ensure finite, write round(pred, 2).

Rationale:
  The weekly seasonal shape is stable across years but the level varies. For short-lag
  origins, anchoring to the prior-year target-week value and scaling by the average of
  recent year-over-year ratios captures year-to-year intensity changes while preserving
  the seasonal level. This reduces error when pure momentum over- or under-shoots the
  expected seasonal value during rapid seasonal transitions (autumn build-up, spring decline).

Deviation from parent: The parent uses damped momentum for all short-lag origins.
This replaces that with a seasonal-ratio approach that anchors to the prior-year
target-week value and scales by the mean of recent year-over-year ratios, falling back
to damped momentum only when the seasonal anchor or ratios are unavailable.
"""

import json
import os
import numpy as np
import pandas as pd


def nearest_value(dates, values, target_date, max_gap=14):
    """Return the value of the observation closest to target_date within max_gap days, else None."""
    if len(dates) == 0:
        return None
    diffs = [abs((d - target_date).days) for d in dates]
    min_diff = min(diffs)
    if min_diff > max_gap:
        return None
    idx = diffs.index(min_diff)
    return float(values[idx])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = task.get("issue_date")
    if issue_date is not None:
        issue_date = pd.Timestamp(issue_date)

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Filter: date <= min(issue_date, target_end_date) and finite admissions
    cutoff = (
        min(issue_date, target_end_date) if issue_date is not None else target_end_date
    )
    df = df[df["date"] <= cutoff]
    df = df[np.isfinite(df["admissions"])]
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    if n == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = df["date"].tolist()
    values = df["admissions"].tolist()
    last_date = dates[-1]
    last_val = float(values[-1])

    lag_days = (target_end_date - last_date).days

    if lag_days <= 120:
        # Short-lag: seasonal ratio with level scaling
        # (a) Find prior-year target-week value
        target_52w_ago = target_end_date - pd.Timedelta(days=364)
        prior_target = nearest_value(dates, values, target_52w_ago, max_gap=14)

        # (b) Compute year-over-year ratios for last up-to-4 observations
        ratios = []
        lookback = min(4, n)
        for i in range(n - lookback, n):
            obs_date = dates[i]
            obs_val = float(values[i])
            obs_prior_date = obs_date - pd.Timedelta(days=364)
            obs_prior_val = nearest_value(dates, values, obs_prior_date, max_gap=14)
            if obs_prior_val is not None and obs_prior_val > 0:
                ratios.append(obs_val / obs_prior_val)

        # (c) Use seasonal ratio if prior_target found and at least one valid ratio
        if prior_target is not None and len(ratios) > 0:
            scale_factor = float(np.mean(ratios))
            pred = prior_target * scale_factor
        else:
            # (d) Fallback: damped momentum
            if n >= 2:
                prev_val = float(values[-2])
                pred = last_val + 0.5 * (last_val - prev_val)
            else:
                pred = last_val
    else:
        # Long-lag: seasonal-naive
        target_52w_ago = target_end_date - pd.Timedelta(days=364)
        tp = nearest_value(dates, values, target_52w_ago, max_gap=14)
        if tp is not None:
            pred = tp
        else:
            pred = last_val

    # Final safety: ensure finite and non-negative
    if not np.isfinite(pred) or pred < 0:
        pred = max(0.0, last_val) if np.isfinite(last_val) else 0.0

    pred = max(0.0, float(pred))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": round(pred, 2)}, f)


if __name__ == "__main__":
    main()
```