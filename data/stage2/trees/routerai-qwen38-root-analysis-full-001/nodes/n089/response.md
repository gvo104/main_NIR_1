```python
"""
Multi-week geometric-mean momentum with seasonal ratio for weekly US influenza
hospital admissions.

Mechanism:
  1. Read task.json and history.csv. Filter to rows with finite admissions
     and date <= min(issue_date, target_end_date). Sort by date.
  2. If no valid rows, write 0.0.
  3. Compute lag_days = (target_end_date - last_date).days.
  4. Helper nearest_value(d): find the observation closest in calendar date
     to d, returning its value only if within 14 days, else None.
  5. If lag_days <= 28 (short-lag branch):
     a. Seasonal component (identical to parent):
        - tp = nearest_value(target_end_date - 364 days)
        - rp = nearest_value(last_date - 364 days)
        - If both found, rp > 0, and last_val is finite:
          scale = clip(last_val / rp, 0.25, 4.0)
          seasonal_pred = tp * scale
        - Else: seasonal_pred = tp if tp is not None else last_val
     b. Momentum component (modified from parent):
        - Determine window: use the last min(3, n-1) week-over-week ratios.
          If n>=4: r1=v[-1]/v[-2], r2=v[-2]/v[-3], r3=v[-3]/v[-4]
          If n==3: r1, r2
          If n==2: r1 only
        - Filter to ratios where denominator > 0 and both values are finite.
        - If no valid ratios: momentum_pred = last_val.
        - Otherwise: geo_mean = exp(mean(log(valid_ratios)))
          damped_growth = 0.5 * (geo_mean - 1.0)
          weeks_ahead = lag_days / 7.0
          momentum_pred = last_val * (1.0 + damped_growth) ** weeks_ahead
     c. Blend: pred = 0.7 * seasonal_pred + 0.3 * momentum_pred
  6. If lag_days > 28 (long-lag branch):
     - pred = nearest_value(target_end_date - 364 days) if found else last_val
  7. Clamp to >= 0, ensure finite, write round(pred, 2).

Rationale: A single-week spike or dip overstates the sustainable trend.
Smoothing the momentum over 2-3 weeks via geometric mean of week-over-week
ratios reduces variance in the momentum component, producing a more stable
forecast that is less sensitive to outlier weeks.

Deviation from check description: The implementation instructions specify
min(3, n-1) ratios, which for the control input (n=111) yields 3 ratios
rather than the 2 mentioned in the check narrative. The qualitative expectation
(momentum lower than parent, blend between seasonal and parent) still holds.

Fallback: If fewer than 1 valid ratio exists, momentum_pred = last_val.
If seasonal_pred is non-finite, use momentum_pred alone. If both non-finite,
use last_val.
"""

import json
import os
import numpy as np
import pandas as pd


def nearest_value(dates, values, target_date, max_gap_days=14):
    """Find the value closest in calendar date to target_date.
    Returns the value if within max_gap_days, else None."""
    if len(dates) == 0:
        return None

    dt_array = np.array(dates, dtype="datetime64[ns]")
    target = np.datetime64(target_date)

    idx = np.searchsorted(dt_array, target)

    candidates = []
    if idx > 0:
        candidates.append(idx - 1)
    if idx < len(dt_array):
        candidates.append(idx)

    if not candidates:
        return None

    best_idx = min(candidates, key=lambda i: abs(dt_array[i] - target))

    gap_days = abs(dt_array[best_idx] - target) / np.timedelta64(1, "D")

    if gap_days <= max_gap_days:
        return values[best_idx]
    return None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = task.get("issue_date")
    if issue_date is not None:
        issue_date = pd.Timestamp(issue_date)

    upper_bound = (
        min(issue_date, target_end_date) if issue_date is not None else target_end_date
    )

    # Read and filter history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")
    df = df[df["admissions"].notna()]
    df = df[df["date"] <= upper_bound]
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = df["date"].tolist()
    values = df["admissions"].astype(float).tolist()
    n = len(values)

    last_date = dates[-1]
    last_val = values[-1]
    lag_days = (target_end_date - last_date).days

    prediction = None

    if lag_days <= 28:
        # Short-lag branch: blend seasonal ratio with multi-week geometric-mean momentum
        target_prior = target_end_date - pd.Timedelta(days=364)
        ref_prior = last_date - pd.Timedelta(days=364)

        tp = nearest_value(dates, values, target_prior, max_gap_days=14)
        rp = nearest_value(dates, values, ref_prior, max_gap_days=14)

        # Seasonal component
        if tp is not None and rp is not None and rp > 0 and np.isfinite(last_val):
            scale = last_val / rp
            scale = float(np.clip(scale, 0.25, 4.0))
            seasonal_pred = tp * scale
        else:
            seasonal_pred = tp if tp is not None else last_val

        # Momentum component: geometric mean of last min(3, n-1) week-over-week ratios
        n_ratios = min(3, n - 1)
        valid_ratios = []

        for i in range(n_ratios):
            # r_i = v[-(i+1)] / v[-(i+2)]
            num_idx = n - 1 - i
            den_idx = n - 2 - i
            if den_idx < 0:
                break
            num_val = values[num_idx]
            den_val = values[den_idx]
            if np.isfinite(num_val) and np.isfinite(den_val) and den_val > 0:
                valid_ratios.append(num_val / den_val)

        if len(valid_ratios) == 0:
            momentum_pred = last_val
        else:
            log_ratios = np.array([np.log(r) for r in valid_ratios])
            geo_mean = float(np.exp(np.mean(log_ratios)))
            damped_growth = 0.5 * (geo_mean - 1.0)
            weeks_ahead = lag_days / 7.0
            momentum_pred = last_val * (1.0 + damped_growth) ** weeks_ahead

        # Blend
        if np.isfinite(seasonal_pred) and np.isfinite(momentum_pred):
            prediction = 0.7 * seasonal_pred + 0.3 * momentum_pred
        elif np.isfinite(momentum_pred):
            prediction = momentum_pred
        elif np.isfinite(seasonal_pred):
            prediction = seasonal_pred
        else:
            prediction = last_val

    else:
        # Long-lag branch: seasonal naive (prior-year same week)
        target_prior = target_end_date - pd.Timedelta(days=364)
        tp = nearest_value(dates, values, target_prior, max_gap_days=14)
        prediction = tp if tp is not None else last_val

    # Final validation and clamping
    if prediction is None or not np.isfinite(prediction) or prediction < 0:
        if np.isfinite(last_val) and last_val >= 0:
            prediction = last_val
        else:
            prediction = 0.0

    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": round(prediction, 2)}, f)


if __name__ == "__main__":
    main()
```