

```python
"""
Season-intensity scaling for long-lag origins in weekly US influenza hospital admissions forecasting.

Mechanism:
- For short-lag origins (0 < gap_days <= 21), use the parent's damped linear trend
  from the last up to 4 recent rows (within 35 days of the last observation).
  The trend slope is the median of per-week slopes. Forecast = last_value + 0.5 * slope * (gap_days / 7).
- For long-lag origins (gap_days > 21):
  1. Compute the seasonal anchor (value near target - 52 weeks, with fallbacks).
  2. Compute peak_recent: max admissions in [last_date - 182 days, last_date].
  3. Compute peak_prior: max admissions in [last_date - 364 days, last_date - 182 days].
  4. If both peaks are found and peak_prior > 0: prediction = seasonal_anchor * (peak_recent / peak_prior).
  5. Otherwise: prediction = seasonal_anchor (no scaling).
- Clamp final prediction to max(0, prediction).

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deterministic O(n) per origin.

Deviation from parent: Added season-intensity ratio scaling in the long-lag branch
to account for inter-seasonal variation in influenza severity. When the most recent
completed season was stronger than the prior season, the anchor is scaled upward,
and vice versa.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def compute_seasonal_anchor(df, target):
    """Compute seasonal anchor: value near target - 52 weeks."""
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
    if not df.empty:
        return float(df.iloc[-1]["admissions"])

    return 0.0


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
        # Compute seasonal anchor as fallback
        seasonal_anchor = compute_seasonal_anchor(df, target)

        # Last observation
        last = df.iloc[-1]
        last_date = last["date"]
        last_y = float(last["admissions"])
        gap_days = (target - last_date).days

        prediction = None

        # Short-lag damped trend branch
        if 0 < gap_days <= 21:
            cutoff = last_date - timedelta(days=35)
            recent = df[df["date"] >= cutoff]

            if len(recent) >= 3:
                recent_tail = recent.tail(4).reset_index(drop=True)

                slopes = []
                for i in range(1, len(recent_tail)):
                    delta_days = (
                        recent_tail.loc[i, "date"] - recent_tail.loc[i - 1, "date"]
                    ).days
                    if delta_days > 0:
                        y_curr = float(recent_tail.loc[i, "admissions"])
                        y_prev = float(recent_tail.loc[i - 1, "admissions"])
                        slope_i = (y_curr - y_prev) / (delta_days / 7.0)
                        slopes.append(slope_i)

                if slopes:
                    s = float(np.median(slopes))
                    if s > 0 and np.isfinite(s):
                        p = last_y + 0.5 * s * (gap_days / 7.0)
                        if np.isfinite(p) and p >= 0:
                            prediction = p

        # Long-lag branch: season-intensity scaling
        if prediction is None and gap_days > 21:
            # Compute peak_recent: max in [last_date - 182 days, last_date]
            recent_window_start = last_date - timedelta(days=182)
            recent_window = df[
                (df["date"] >= recent_window_start) & (df["date"] <= last_date)
            ]
            peak_recent = (
                float(recent_window["admissions"].max())
                if not recent_window.empty
                else None
            )

            # Compute peak_prior: max in [last_date - 364 days, last_date - 182 days]
            prior_window_start = last_date - timedelta(days=364)
            prior_window_end = last_date - timedelta(days=182)
            prior_window = df[
                (df["date"] >= prior_window_start) & (df["date"] <= prior_window_end)
            ]
            peak_prior = (
                float(prior_window["admissions"].max())
                if not prior_window.empty
                else None
            )

            # Apply scaling if both peaks are available and peak_prior > 0
            if (
                peak_recent is not None
                and peak_prior is not None
                and peak_prior > 0
                and np.isfinite(peak_recent)
                and np.isfinite(peak_prior)
            ):
                ratio = peak_recent / peak_prior
                p = seasonal_anchor * ratio
                if np.isfinite(p) and p >= 0:
                    prediction = p
                else:
                    prediction = seasonal_anchor
            else:
                prediction = seasonal_anchor

        # Final fallback (covers gap_days <= 0 or any unhandled case)
        if prediction is None:
            prediction = seasonal_anchor

        prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```