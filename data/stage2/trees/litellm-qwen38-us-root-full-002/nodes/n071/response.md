

```python
"""
Recency-weighted multi-season seasonal base.

Mechanism:
1. Read task.json and history.csv, sort by date, use only published rows.
2. Compute lag_days = (target_end_date - last_date).days.
3. Build multi-season base:
   For k=1,2,3: candidate_date = target_end_date - 364*k.
   Find exact row or nearest within ±7 days. Keep finite nonnegative values.
   - If none found: base = median(last 52 admissions), or 0 if none.
   - If one found: base = that value.
   - If two or more: recency weights w=0.75^(k-1), normalize over found
     candidates, base = sum(w*value)/sum(w).
4. If lag_days <= 28 (short-lag branch):
   - prior_value = value near (last_date - 364) within ±7 days.
   - If prior_value is finite and > 0: ratio = last_value/prior_value,
     prediction = base * ratio.
   - Otherwise: prediction = base.
5. If lag_days > 28 (long-lag branch): prediction = base.
6. Clamp to finite nonnegative.

Applicability: For long-lag origins (>28 days), the latest observation is months
before target, so the relevant signal is previous seasons at the same calendar
week. A recency-weighted average of up to three prior same-week candidates
reduces single-season variance compared to using only the k=1 analogue.
For short lags, applying the latest single YoY ratio to this multi-season base
retains current-scale information without the multi-ratio averaging of n016.

Deviation: None from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def find_value_near_date(df, target_date, tolerance_days=7):
    """Find value at target_date using exact match or nearest within ±tolerance_days.
    Returns None if no match found."""
    if len(df) == 0:
        return None

    # Exact match
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        val = float(exact.iloc[0]["admissions"])
        if np.isfinite(val):
            return val
        return None

    # Within tolerance: pick the closest date
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=tolerance_days)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        val = float(df.loc[closest_idx, "admissions"])
        if np.isfinite(val):
            return val
    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Ensure admissions are numeric
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")
    df = df.dropna(subset=["admissions"]).reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Step 1: Compute lag between last observation and target
    last_observed_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_observed_date).days

    # Step 2: Build multi-season base from up to 3 prior-year candidates
    candidates = []  # list of (k, value)
    for k in range(1, 4):
        candidate_date = target_end_date - pd.Timedelta(days=364 * k)
        val = find_value_near_date(df, candidate_date, tolerance_days=7)
        if val is not None and np.isfinite(val) and val >= 0:
            candidates.append((k, val))

    if len(candidates) == 0:
        # Fallback: median of last 52 admissions
        last52 = df.tail(52)
        if len(last52) > 0:
            base = float(last52["admissions"].median())
            if not np.isfinite(base):
                base = 0.0
        else:
            base = 0.0
    elif len(candidates) == 1:
        base = candidates[0][1]
    else:
        # Recency-weighted average: w = 0.75^(k-1)
        weights = [0.75 ** (k - 1) for k, _ in candidates]
        values = [v for _, v in candidates]
        base = sum(w * v for w, v in zip(weights, values)) / sum(weights)

    # Step 3: Apply YoY ratio for short lags
    if lag_days <= 28:
        last_obs_value = float(df["admissions"].iloc[-1])
        prior_year_date = last_observed_date - pd.Timedelta(days=364)
        prior_year_value = find_value_near_date(df, prior_year_date, tolerance_days=7)

        if (
            prior_year_value is not None
            and np.isfinite(prior_year_value)
            and prior_year_value > 0
        ):
            ratio = last_obs_value / prior_year_value
            prediction = base * ratio
        else:
            prediction = base
    else:
        # Long lag: no ratio applied
        prediction = base

    # Step 4: Clamp to finite nonnegative
    prediction = float(prediction)
    if not np.isfinite(prediction) or np.isnan(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```