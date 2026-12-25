

```python
"""
Median multi-week year-over-year ratio for seasonal component in weekly US influenza hospital admissions.

Mechanism:
- For short-lag origins (0 < gap_days <= 21): Compute a seasonal anchor at target-52 weeks
  using the prev_value helper (exact, nearest within 7 days, median within ±4 weeks, or None).
  Instead of a single-week ratio (parent approach), compute the median of YoY ratios over
  the last min(4, len(df)) rows. For each row (d_i, y_i), compute base_i = prev_value(df, d_i - 52w).
  If base_i is valid (> 0), record ratio_i = y_i / base_i. The median of these ratios is
  clipped to [0.5, 2.0]. The seasonal prediction is anchor * median_r. The final prediction
  is a 50/50 blend of last_y (naive) and the seasonal prediction.
- For long-lag origins (gap > 21): Use the seasonal anchor (exact target-52 weeks,
  nearest 7 days, median 48-56 weeks, last_y, 0) unchanged from parent.
- If gap <= 0: prediction = last_y.
- Fallbacks: if anchor is None or <= 0, or no valid ratios, prediction = last_y.
  If df empty, prediction = 0. Clip to >= 0, replace non-finite with 0.

Rationale: A single weekly ratio is sensitive to noise (e.g., a reporting anomaly in one week).
Using the median over 3-4 weeks provides a more stable estimate of the year-over-year level shift,
reducing variance in the seasonal component and improving MAE.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deterministic O(n) per origin.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def prev_value(df, d):
    """Find the admissions value at date d using hierarchical fallback.
    
    Returns exact match, nearest within 7 days, median within ±4 weeks, or None.
    """
    if df.empty:
        return None

    # Exact match
    exact = df[df["date"] == d]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])

    # Nearest within 7 days
    diff = (df["date"] - d).dt.days.abs()
    near_mask = diff <= 7
    if near_mask.any():
        nearest_idx = diff[near_mask].idxmin()
        return float(df.loc[nearest_idx, "admissions"])

    # Median of dates within d-4 weeks to d+4 weeks
    lower = d - timedelta(weeks=4)
    upper = d + timedelta(weeks=4)
    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
    if not window.empty:
        return float(window["admissions"].median())

    return None


def compute_seasonal_anchor(df, target):
    """Compute seasonal anchor for long-lag: value near target - 52 weeks."""
    if df.empty:
        return 0.0

    anchor_date = target - timedelta(weeks=52)

    # Exact match
    exact = df[df["date"] == anchor_date]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])

    # Nearest within 7 days
    diff = (df["date"] - anchor_date).dt.days.abs()
    near_mask = diff <= 7
    if near_mask.any():
        nearest_idx = diff[near_mask].idxmin()
        return float(df.loc[nearest_idx, "admissions"])

    # Median of rows between target - 56 weeks and target - 48 weeks
    lower = target - timedelta(weeks=56)
    upper = target - timedelta(weeks=48)
    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
    if not window.empty:
        return float(window["admissions"].median())

    # Last value
    return float(df.iloc[-1]["admissions"])


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv(history_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last = df.iloc[-1]
        last_date = last["date"]
        last_y = float(last["admissions"])
        gap_days = (target - last_date).days

        if gap_days <= 0:
            prediction = last_y
        elif gap_days <= 21:
            # Short-lag branch: median multi-week YoY ratio blended with naive
            anchor_date = target - timedelta(weeks=52)
            anchor = prev_value(df, anchor_date)

            if anchor is None or anchor <= 0:
                prediction = last_y
            else:
                # Compute median ratio over last min(4, len(df)) rows
                n_recent = min(4, len(df))
                recent = df.iloc[-n_recent:]
                ratios = []

                for _, row in recent.iterrows():
                    d_i = row["date"]
                    y_i = float(row["admissions"])
                    base_date = d_i - timedelta(weeks=52)
                    base_i = prev_value(df, base_date)
                    if base_i is not None and base_i > 0:
                        r_i = y_i / base_i
                        if np.isfinite(r_i) and r_i > 0:
                            ratios.append(r_i)

                if len(ratios) == 0:
                    prediction = last_y
                else:
                    median_r = float(np.median(ratios))
                    median_r = float(np.clip(median_r, 0.5, 2.0))
                    seasonal = anchor * median_r
                    prediction = 0.5 * last_y + 0.5 * seasonal
        else:
            # Long-lag branch: parent seasonal anchor
            prediction = compute_seasonal_anchor(df, target)

        prediction = max(0.0, float(prediction))
        if not np.isfinite(prediction):
            prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```