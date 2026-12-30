

```python
"""
Short-lag backtested 364-day blend for Texas influenza hospital admissions.

Mechanism:
- Read task.json for issue_date and target_end_date.
- Read history.csv, filter to rows with date <= issue_date.
- If no rows remain, predict 0.0.
- Compute lag_days = (target_end_date - last_obs_date).days.
- If lag_days > 28 (long-lag): use seasonal match (target_end_date - 364 days),
  falling back to last observation if no match within 7 days.
- If lag_days <= 28 (short-lag):
  * p = last observation's admissions
  * s = admissions from the row closest to (target_end_date - 364 days) within
    7 days (choosing the later date if tied); if no such row, prediction = p.
  * Determine alpha in [0, 1] via 14-day-ahead backtesting:
    - Build training pairs from rows d where d+14 is also a row date,
      d+14 <= issue_date, and a seasonal value for d+14 exists.
    - For each pair: y = admissions[d+14], x_p = admissions[d], x_s = seasonal.
    - Grid-search alpha in {0, 0.05, ..., 1.0} minimizing MAE of
      alpha*x_p + (1-alpha)*x_s vs y. On ties, choose alpha=1.
    - If fewer than 10 valid training pairs, set alpha=1.
  * Prediction = max(0, alpha*p + (1-alpha)*s).

This direction modifies only the parent's short-lag branch to blend the last
published value with the closest 364-day-earlier target week, with the blend
weight chosen by backtesting. When the seasonal week carries information the
blend improves over pure persistence; otherwise the backtest will favor
alpha near 1 (persistence).
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def find_seasonal_value(df, target_date):
    """Find admissions from the row closest to target_date within 7 days.
    If tied on distance, choose the later date. Returns None if no match."""
    date_diffs = (df["date"] - target_date).abs()
    min_diff = date_diffs.min()
    if min_diff > pd.Timedelta(days=7):
        return None
    candidates = df[date_diffs == min_diff]
    if len(candidates) == 0:
        return None
    # Choose the later date if tied
    latest_idx = candidates["date"].idxmax()
    return float(df.loc[latest_idx, "admissions"])


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_admissions = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days > 28:
            # Long-lag branch: seasonal match or fallback to last observation
            seasonal_target = target_end_date - timedelta(days=364)
            s = find_seasonal_value(df, seasonal_target)
            if s is not None:
                prediction = max(0.0, s)
            else:
                prediction = max(0.0, last_obs_admissions)
        else:
            # Short-lag branch: backtested 364-day blend
            p = last_obs_admissions

            # Find seasonal value s for the target week
            seasonal_target = target_end_date - timedelta(days=364)
            s = find_seasonal_value(df, seasonal_target)

            if s is None:
                prediction = p
            else:
                # Build training set for alpha selection
                date_to_adm = dict(zip(df["date"], df["admissions"]))
                dates_set = set(df["date"])

                y_list = []
                xp_list = []
                xs_list = []

                for i in range(len(df)):
                    d = df["date"].iloc[i]
                    d_plus_14 = d + timedelta(days=14)

                    # d+14 must be a row date in history
                    if d_plus_14 not in dates_set:
                        continue

                    # d+14 must be <= issue_date (no future info)
                    if d_plus_14 > issue_date:
                        continue

                    # Seasonal value for d+14
                    seasonal_target_d = d_plus_14 - timedelta(days=364)
                    x_s = find_seasonal_value(df, seasonal_target_d)
                    if x_s is None:
                        continue

                    y = float(date_to_adm[d_plus_14])
                    x_p = float(df["admissions"].iloc[i])

                    y_list.append(y)
                    xp_list.append(x_p)
                    xs_list.append(x_s)

                if len(y_list) < 10:
                    alpha = 1.0
                else:
                    y_arr = np.array(y_list)
                    xp_arr = np.array(xp_list)
                    xs_arr = np.array(xs_list)

                    best_alpha = 1.0
                    best_mae = np.inf

                    for a in np.arange(0.0, 1.01, 0.05):
                        a = round(a, 2)
                        pred = a * xp_arr + (1.0 - a) * xs_arr
                        mae = np.mean(np.abs(pred - y_arr))
                        if mae < best_mae - 1e-9:
                            best_mae = mae
                            best_alpha = a
                        elif abs(mae - best_mae) <= 1e-9:
                            # Tie: prefer larger alpha (alpha=1 if available)
                            if a > best_alpha:
                                best_alpha = a

                    alpha = best_alpha

                prediction = max(0.0, alpha * p + (1.0 - alpha) * s)

    # Ensure finite nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```