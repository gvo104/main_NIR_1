

```python
"""
Long-lag spring seasonal-intensity ratio for weekly Texas influenza hospital admissions.

Mechanism:
- Compute the lag between the last published observation and target_end_date.
- Compute a seasonal reference date: target_end_date - 364 days (one 52-week year).
- Find the single history row with the minimum absolute date difference to the
  seasonal reference date. Set seasonal_estimate = that row's admissions value.
- If lag > 14 days:
  - current_anchor = admissions at last_date (the most recent observation).
  - prev_anchor_date = last_date - 364 days.
  - prev_anchor = closest admissions value to prev_anchor_date (earliest date on ties).
  - If current_anchor <= 0 or prev_anchor <= 0: prediction = seasonal_estimate.
  - Otherwise: ratio = clip(current_anchor / prev_anchor, 0.25, 4.0),
    prediction = seasonal_estimate * ratio.
- If lag <= 14 days:
  - prediction = 0.5 * median(last min(4, n) admissions) + 0.5 * seasonal_estimate.

Deviation from parent (n044): The parent uses only seasonal_estimate for long lags.
This version scales seasonal_estimate by the year-over-year ratio of the current
endpoint to the previous-year endpoint at the same calendar position, capturing
input-specific seasonal intensity changes that the parent discards.

Control check: target_end_date=2024-11-16, last_obs=2024-04-27 (admissions=150),
lag=203>14, seasonal_ref=2023-11-18 (admissions=373),
prev_anchor_date=2023-04-29 (admissions=110),
ratio=150/110≈1.3636, prediction=373*1.3636≈508.64.
"""

import json
import math
import os

import pandas as pd


def find_closest(df, target_date):
    """Find the admissions value of the row closest to target_date.
    Returns (value, date) or (None, None) if df is empty."""
    if len(df) == 0:
        return None, None
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    # Get all rows with minimum difference, pick earliest date
    mask = diffs == min_diff
    candidates = df[mask].sort_values("date")
    return float(candidates.iloc[0]["admissions"]), candidates.iloc[0]["date"]


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"]) if "issue_date" in task else None

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter: keep rows with date <= issue_date if available, else date <= target_end_date
    if issue_date is not None:
        df = df[df["date"] <= issue_date].reset_index(drop=True)
    else:
        df = df[df["date"] <= target_end_date].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df.iloc[-1]["date"]
        lag_days = (target_end_date - last_date).days

        # Compute seasonal reference date: 364 days before target_end_date
        seasonal_ref = target_end_date - pd.Timedelta(days=364)

        # Find the single closest row to the seasonal reference
        seasonal_estimate, _ = find_closest(df, seasonal_ref)
        if seasonal_estimate is None:
            seasonal_estimate = 0.0

        if lag_days > 14:
            # Long-lag: use seasonal intensity ratio
            current_anchor = float(df.iloc[-1]["admissions"])
            prev_anchor_date = last_date - pd.Timedelta(days=364)
            prev_anchor, _ = find_closest(df, prev_anchor_date)

            if prev_anchor is None or current_anchor <= 0 or prev_anchor <= 0:
                prediction = seasonal_estimate
            else:
                ratio = current_anchor / prev_anchor
                ratio = max(0.25, min(4.0, ratio))
                prediction = seasonal_estimate * ratio
        else:
            # Short-lag: blend recent level with seasonal estimate
            k = min(4, n)
            recent_level = float(df["admissions"].iloc[-k:].median())
            prediction = 0.5 * recent_level + 0.5 * seasonal_estimate

    # Safety: ensure finite and nonnegative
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