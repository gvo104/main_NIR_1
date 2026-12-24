

```python
#!/usr/bin/env python3
"""
Recency-weighted multi-year seasonal forecast for weekly US influenza hospital admissions.

Mechanism:
- Read history.csv and task.json; sort by date.
- Compute w = (target_end_date - last_obs_date).days / 7.0.
- If n == 0: prediction = 0. If n == 1: prediction = last value.
- If n >= 2 and w <= 4 (short-lag branch):
    prediction = 0.7 * last_obs + 0.3 * seasonal_avg (same as parent).
- If n >= 2 and w > 4 (long-lag branch):
    (1) Determine target ISO week from target_end_date.
    (2) For each distinct calendar year in history, compute the Saturday of that ISO week;
        find the closest history date within 7 days; record (year, value) pairs.
    (3) If no pairs found: prediction = median of all admissions.
    (4) Otherwise: for each pair, compute weight = 0.5 ** ((max_year - year) / 1.0)
        where max_year is the maximum year among matched pairs.
        prediction = sum(weight_i * value_i) / sum(weight_i).
    (5) Clip to >= 0. Write finite JSON to ./working/prediction.json.

Deviation from parent: The long-lag branch replaces the equal-weight mean with
exponential recency decay (half-life 1 year), so more recent seasons' same-week
values receive higher weight. This anchors the forecast to the most recent
completed season's intensity, which is expected to be more informative about
the upcoming season than older seasons.
"""

import json
import os
from datetime import datetime, timedelta
import numpy as np
import pandas as pd


def saturday_of_iso_week(year, week):
    """Return the Saturday (as datetime) of the given ISO week in the given calendar year."""
    jan4 = datetime(year, 1, 4)
    monday_w1 = jan4 - timedelta(days=jan4.weekday())
    monday_target = monday_w1 + timedelta(weeks=week - 1)
    saturday = monday_target + timedelta(days=5)
    return saturday


def compute_seasonal_avg(df, target_end_date):
    """Compute multi-year average of the target ISO week across available prior years.

    Returns the mean of matched values, or None if no values are found.
    """
    target_iso = target_end_date.isocalendar()
    target_week = target_iso[1]  # ISO week number

    years = sorted(df["date"].dt.year.unique())

    values = []
    for year in years:
        candidate = saturday_of_iso_week(int(year), target_week)
        candidate_ts = pd.Timestamp(candidate)

        diffs = (df["date"] - candidate_ts).abs()
        min_diff = diffs.min()

        if min_diff <= pd.Timedelta(days=7):
            idx = diffs.idxmin()
            values.append(float(df["admissions"].iloc[idx]))

    if len(values) >= 1:
        return float(np.mean(values))
    return None


def compute_recency_weighted_seasonal(df, target_end_date):
    """Compute recency-weighted mean of the target ISO week across available prior years.

    Uses exponential decay with half-life 1 year, anchored to the most recent matched year.
    Returns the weighted mean, or None if no values are found.
    """
    target_iso = target_end_date.isocalendar()
    target_week = target_iso[1]

    years = sorted(df["date"].dt.year.unique())

    pairs = []  # (year, value)
    for year in years:
        candidate = saturday_of_iso_week(int(year), target_week)
        candidate_ts = pd.Timestamp(candidate)

        diffs = (df["date"] - candidate_ts).abs()
        min_diff = diffs.min()

        if min_diff <= pd.Timedelta(days=7):
            idx = diffs.idxmin()
            pairs.append((int(year), float(df["admissions"].iloc[idx])))

    if len(pairs) == 0:
        return None

    max_year = max(y for y, _ in pairs)

    total_weight = 0.0
    weighted_sum = 0.0
    for year, value in pairs:
        weight = 0.5 ** ((max_year - year) / 1.0)
        weighted_sum += weight * value
        total_weight += weight

    if total_weight == 0.0:
        return None

    return weighted_sum / total_weight


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_obs_date = df["date"].iloc[-1]
        w = (target_end_date - last_obs_date).days / 7.0

        if w <= 4:
            # Short-lag branch: seasonal blend with last observation
            last_val = float(df["admissions"].iloc[-1])
            seasonal_avg = compute_seasonal_avg(df, target_end_date)

            if seasonal_avg is not None:
                prediction = 0.7 * last_val + 0.3 * seasonal_avg
            else:
                prediction = last_val
            prediction = max(0.0, prediction)

        else:
            # Long-lag branch: recency-weighted multi-year same-week
            recency_avg = compute_recency_weighted_seasonal(df, target_end_date)

            if recency_avg is not None:
                prediction = recency_avg
            else:
                prediction = float(df["admissions"].median())
            prediction = max(0.0, prediction)

    # Ensure finite
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```