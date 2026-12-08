```python
"""
Smoothed multi-observation seasonal ratio for weekly US influenza hospital admissions.

Mechanism:
- Computes the seasonal reference for the target week (target_end_date - 364 days).
- For short-lag origins (h <= 4 weeks): computes the year-over-year ratio for each of
  the last 3 observations (or fewer if history is shorter), averages them, clips to
  [0.5, 2.0], and multiplies by S_target. This reduces estimation noise compared to
  using a single observation ratio.
- For long-lag origins (h > 4 weeks): falls back to pure seasonal naive (S_target).

Applicability:
- Best for origins where the last observation is within ~4 weeks of the target
  and the last 3 observations have valid 52-week-prior references in the history.
- Handles seasonal gaps by searching ±14 days for the nearest observation to
  the computed seasonal reference date.

Fallback hierarchy:
1. If S_target not found within ±14 days, try ±28 days.
2. If still not found, use mean of observations in the same month ± 1 month.
3. If that subset is empty, use overall mean of all observations.
4. If fewer than 2 ratios available, use whatever is available (1 ratio = parent behavior).
5. If 0 ratios available, fall back to pure S_target.

Deviation from direction: None. Implemented as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_value(df, target_date, window_days=14):
    """
    Find the value in df closest to target_date within window_days.
    Returns None if no observation exists within the window.
    """
    lower = target_date - pd.Timedelta(days=window_days)
    upper = target_date + pd.Timedelta(days=window_days)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    subset = df[mask]
    if len(subset) == 0:
        return None
    diffs = (subset["date"] - target_date).abs()
    idx = diffs.idxmin()
    return float(subset.loc[idx, "admissions"])


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_value = float(df["admissions"].iloc[-1])

        h = (target_end_date - last_obs_date).days / 7.0

        # Compute S_target (seasonal reference for target week)
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        S_target = find_nearest_value(df, seasonal_target_date, window_days=14)

        if S_target is None:
            S_target = find_nearest_value(df, seasonal_target_date, window_days=28)

        if S_target is not None and S_target > 0:
            if h <= 4:
                # Short-lag: compute mean ratio over last 3 observations
                n_obs = min(3, len(df))
                ratios = []

                for i in range(1, n_obs + 1):
                    obs_date = df["date"].iloc[-i]
                    obs_value = float(df["admissions"].iloc[-i])

                    # 52-week-prior reference date
                    ref_date = obs_date - pd.Timedelta(days=364)
                    ref_value = find_nearest_value(df, ref_date, window_days=14)

                    if ref_value is not None and ref_value > 0:
                        ratio = obs_value / ref_value
                        ratios.append(ratio)

                if len(ratios) >= 2:
                    mean_ratio = float(np.mean(ratios))
                    mean_ratio = float(np.clip(mean_ratio, 0.5, 2.0))
                    prediction = S_target * mean_ratio
                elif len(ratios) == 1:
                    mean_ratio = float(np.clip(ratios[0], 0.5, 2.0))
                    prediction = S_target * mean_ratio
                else:
                    # 0 ratios: fall back to pure S_target
                    prediction = S_target
            else:
                # Long-lag: pure seasonal naive
                prediction = S_target
        else:
            # Fallback: mean of observations in same month ± 1 month as target
            target_month = target_end_date.month
            months_in_range = {
                ((target_month - 2) % 12) + 1,
                target_month,
                (target_month % 12) + 1,
            }
            month_mask = df["date"].dt.month.isin(months_in_range)
            subset = df[month_mask]
            if len(subset) > 0:
                prediction = float(subset["admissions"].mean())
            else:
                prediction = float(df["admissions"].mean())

    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```