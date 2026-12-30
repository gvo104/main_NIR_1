

```python
"""
Damped Multi-Week Seasonal Ratio for weekly Illinois influenza hospital admissions.

Mechanism:
1. Read task.json for target_end_date; read history.csv, sort by date.
2. Compute target_analogue_date = target_end_date - 365 days.
   Find closest row within 42 days → A_target. Fallback: A_target = last_obs.
3. For each of the last min(4, n) rows: compute analogue_date_i = row_date - 365 days;
   find closest history row within 42 days → A_i. If A_i > 0, ratio_i = value_i / A_i.
4. If no valid ratios exist: fall back to parent's method
   (0.8*last_obs + 0.2*A_target for lag≤30, else A_target).
5. avg_ratio = mean of valid ratios.
6. target_lag = (target_end_date - last_obs_date).days.
7. dampening = 1.0 / (1.0 + target_lag / 100.0).
8. damped_ratio = 1.0 + dampening * (avg_ratio - 1.0).
9. prediction = damped_ratio * A_target.
10. Clamp: prediction = max(0.0, prediction). Ensure finite.
11. Write {"prediction": prediction} to ./working/prediction.json.

Rationale: Averaging ratios from the last 4 weeks reduces noise in the intensity
estimate compared to a single-week ratio. Dampening the ratio toward 1.0 for
long lags (where year-over-year effects may not persist over 6+ months)
prevents extreme predictions. This is expected to improve on the undamped
ratio for long-lag origins (161-203 day gaps) where a single spring ratio
may not transfer to a fall target.

Deviation from check: The control check illustrates the mechanism with a
single ratio for clarity, but the implementation uses all last-4-week ratios
as specified in the direction instructions.
"""

import json
import os

import numpy as np
import pandas as pd


def find_closest_analogue(df, target_date, max_days=42):
    """Find the closest row in df to target_date within max_days.
    Returns (value, found) tuple."""
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs.iloc[idx].days
    if min_diff_days <= max_days:
        return float(df["admissions"].iloc[idx]), True
    return None, False


def main():
    # Step 1: Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_obs = float(df["admissions"].iloc[-1])
    last_obs_date = df["date"].iloc[-1]

    # Step 2: Compute target analogue
    target_analogue_date = target_end_date - pd.Timedelta(days=365)
    A_target, found = find_closest_analogue(df, target_analogue_date, max_days=42)
    if not found:
        A_target = last_obs

    # Step 3: Compute ratios from last min(4, n) rows
    n_recent = min(4, n)
    recent_rows = df.iloc[-n_recent:]
    ratios = []

    for _, row in recent_rows.iterrows():
        row_date = row["date"]
        row_value = float(row["admissions"])
        analogue_date_i = row_date - pd.Timedelta(days=365)
        A_i, found_i = find_closest_analogue(df, analogue_date_i, max_days=42)
        if found_i and A_i > 0:
            ratios.append(row_value / A_i)

    # Step 4-9: Main mechanism or fallback
    if not ratios:
        # Fallback to parent's method
        target_lag = (target_end_date - last_obs_date).days
        if target_lag <= 30:
            prediction = 0.8 * last_obs + 0.2 * A_target
        else:
            prediction = A_target
    else:
        # Step 5: Average ratio
        avg_ratio = float(np.mean(ratios))

        # Step 6: Target lag
        target_lag = (target_end_date - last_obs_date).days

        # Step 7: Dampening factor
        dampening = 1.0 / (1.0 + target_lag / 100.0)

        # Step 8: Damped ratio
        damped_ratio = 1.0 + dampening * (avg_ratio - 1.0)

        # Step 9: Prediction
        prediction = damped_ratio * A_target

    # Step 10: Clamp to nonnegative and ensure finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Step 11: Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```