

```python
"""
Trend-extrapolated persistence blend for weekly California influenza hospital admissions.

Mechanism:
- For short-lag origins (gap <= 60 days between latest history date and target_end_date):
  1. P = admissions at the latest history date (persistence signal).
  2. Fit OLS linear regression to the last min(6, n) weeks of admissions vs. week index (0..k-1).
  3. Extrapolate 1 week: P_trend = intercept + slope * k.
  4. Clip P_trend to [0, 2*P] to prevent extreme extrapolation.
  5. If fewer than 4 data points available, set P_trend = P.
  6. S = 52-week seasonal anchor: nearest row to (target_end_date - 364 days) within 14 days;
     fallback: median of rows in the analogue's ISO year+week;
     fallback: median of Nov 1 – Jan 31 in the analogue calendar year;
     fallback: overall median.
  7. Forecast = 0.7 * P_trend + 0.3 * S.
  8. If S nonfinite, use P_trend; if P_trend nonfinite, use S.

- For long-lag origins (gap > 60 days):
  Retain the parent's multi-year same-week seasonal median
  (rows within 7 days of target_end_date - 364*k for k=1,2,...) scaled by
  the latest valid same-week-last-year ratio clipped to [0.5, 1.5].

This direction improves on the parent by incorporating a linear trend extrapolation
of the recent trajectory instead of using only the single latest observation,
capturing momentum in rising/falling flu seasons.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def parent_logic(history, target_end_date):
    """Parent's original 52-week analogue logic with fallbacks."""
    analogue_date = target_end_date - timedelta(days=364)
    analogue_ts = pd.Timestamp(analogue_date)

    dist_days = (history["date"] - analogue_ts).abs().dt.days
    min_dist_idx = dist_days.idxmin()
    min_dist = int(dist_days.loc[min_dist_idx])

    if min_dist <= 14:
        forecast = float(history.loc[min_dist_idx, "admissions"])
    else:
        # Fallback 1: ISO week match in the analogue's ISO year
        iso_year, iso_week, _ = analogue_date.isocalendar()
        iso_cal = history["date"].dt.isocalendar()
        mask = (iso_cal["year"] == iso_year) & (iso_cal["week"] == iso_week)
        candidates = history.loc[mask, "admissions"]

        if len(candidates) > 0:
            forecast = float(candidates.median())
        else:
            # Fallback 2: median of Nov 1 – Jan 31 in the analogue's calendar year
            year = analogue_date.year
            nov_start = pd.Timestamp(year=year, month=11, day=1)
            jan_end = pd.Timestamp(year=year + 1, month=1, day=31)
            mask2 = (history["date"] >= nov_start) & (history["date"] <= jan_end)
            candidates2 = history.loc[mask2, "admissions"]

            if len(candidates2) > 0:
                forecast = float(candidates2.median())
            else:
                # Fallback 3: overall median
                forecast = float(history["admissions"].median())

    return forecast


def find_nearest_row(history, target_date, max_days=14):
    """
    Find the nearest row in history to target_date within max_days.
    Ties are broken by choosing the earlier date.
    Returns the row (Series) or None if no row within max_days.
    """
    target_ts = pd.Timestamp(target_date)
    dist_days = (history["date"] - target_ts).abs().dt.days
    min_dist = int(dist_days.min())

    if min_dist > max_days:
        return None

    # Get all rows with minimum distance
    min_mask = dist_days == min_dist
    min_rows = history.loc[min_mask]

    if len(min_rows) == 0:
        return None

    # Ties choose earlier date
    min_rows_sorted = min_rows.sort_values("date")
    return min_rows_sorted.iloc[0]


def compute_trend_extrapolation(admissions_series, P):
    """
    Fit OLS to last min(6, n) weeks and extrapolate 1 week ahead.
    Returns P_trend clipped to [0, 2*P].
    If fewer than 4 data points, returns P.
    """
    n = len(admissions_series)
    k = min(6, n)

    if k < 4:
        return P

    # Take the last k values
    recent = admissions_series.iloc[-k:].values.astype(float)
    x = np.arange(k, dtype=float)
    y = recent

    # OLS: y = intercept + slope * x
    # Using numpy polyfit for numerical stability
    if k == 1:
        slope = 0.0
        intercept = y[0]
    else:
        coeffs = np.polyfit(x, y, 1)
        slope = coeffs[0]
        intercept = coeffs[1]

    # Extrapolate to index k (one step beyond the last observed index k-1)
    P_trend = intercept + slope * k

    # Clip to [0, 2*P]
    P_trend = max(0.0, min(P_trend, 2.0 * P))

    return P_trend


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")
    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    # Read history
    history = pd.read_csv("./input/history.csv")
    history["date"] = pd.to_datetime(history["date"])
    history = history.sort_values("date").reset_index(drop=True)

    # Keep rows on or before issue_date
    history = history[history["date"] <= pd.Timestamp(issue_date)].reset_index(
        drop=True
    )

    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    # If fewer than 4 rows, use overall median as fallback
    if len(history) < 4:
        forecast = float(history["admissions"].median())
        forecast = max(0.0, forecast)
        if not np.isfinite(forecast):
            forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    latest_history_date = history["date"].iloc[-1].to_pydatetime()
    gap = (target_end_date - latest_history_date).days

    if gap <= 60:
        # Short-lag branch: trend-extrapolated persistence blended with seasonal anchor
        P = float(history["admissions"].iloc[-1])

        # Compute trend extrapolation
        P_trend = compute_trend_extrapolation(history["admissions"], P)

        # Compute S using parent's 52-week logic
        S = parent_logic(history, target_end_date)

        # Handle nonfinite/missing cases
        if not np.isfinite(P_trend):
            forecast = S
        elif not np.isfinite(S):
            forecast = P_trend
        else:
            forecast = 0.7 * P_trend + 0.3 * S
    else:
        # Long-lag branch: parent's multi-year same-week seasonal median with scale
        first_history_date = history["date"].iloc[0].to_pydatetime()
        candidates = []

        k = 1
        while True:
            anchor = target_end_date - timedelta(days=364 * k)
            if anchor < first_history_date:
                break
            anchor_ts = pd.Timestamp(anchor)
            mask = (history["date"] - anchor_ts).abs().dt.days <= 7
            rows = history.loc[mask, "admissions"]
            candidates.extend(rows.tolist())
            k += 1

        if len(candidates) > 0:
            base = float(np.median(candidates))

            # Find scale factor by scanning from latest backward
            scale = 1.0
            for i in range(len(history) - 1, -1, -1):
                d = history["date"].iloc[i]
                d_admissions = float(history["admissions"].iloc[i])
                prior_date = d.to_pydatetime() - timedelta(days=364)
                nearest = find_nearest_row(history, prior_date, max_days=14)
                if nearest is not None:
                    prior_admissions = float(nearest["admissions"])
                    if prior_admissions > 0:
                        ratio = d_admissions / prior_admissions
                        scale = float(np.clip(ratio, 0.5, 1.5))
                        break

            forecast = base * scale
        else:
            # No seasonal candidates found; fall back to parent's logic
            forecast = parent_logic(history, target_end_date)

    # Ensure nonnegative and finite
    forecast = max(0.0, forecast)
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```