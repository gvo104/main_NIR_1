```python
"""
YoY ratio trend extrapolation for weekly US influenza hospital admissions.

Mechanism:
- Computes the seasonal reference S_target for the target week (target_end_date - 364 days).
- For short-lag origins (h <= 4 weeks): computes the year-over-year ratio for each of
  the last min(6, len(df)) observations. Each ratio is paired with its temporal distance
  from the target (weeks_before_target). A linear trend is fitted via OLS (numpy polyfit)
  to these (t, ratio) pairs and projected to t=0 (the target date). This captures the
  momentum of the YoY ratio during the autumn rise phase, where the ratio itself is
  trending upward as the current season accelerates relative to last year.
- For long-lag origins (h > 4 weeks): falls back to pure seasonal naive (S_target).

Applicability:
- Best for origins where the last observation is within ~4 weeks of the target
  and at least 3 observations have valid 52-week-prior references in the history.
- During the rise phase (Oct-Nov), the linear trend extrapolation should outperform
  a static ratio by capturing the acceleration.

Fallback hierarchy:
1. If S_target not found within ±14 days, try ±28 days.
2. If still not found, use mean of observations in the same month ± 1 month.
3. If that subset is empty, use overall mean of all observations.
4. If fewer than 3 valid (t, ratio) pairs, use the single most recent ratio (clipped).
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

        h = (target_end_date - last_obs_date).days / 7.0

        # Compute S_target (seasonal reference for target week)
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        S_target = find_nearest_value(df, seasonal_target_date, window_days=14)

        if S_target is None:
            S_target = find_nearest_value(df, seasonal_target_date, window_days=28)

        if S_target is not None and S_target > 0:
            if h <= 4:
                # Short-lag: compute YoY ratios for last min(6, len(df)) observations
                n_obs = min(6, len(df))
                pairs = []  # list of (t, ratio) where t = weeks before target

                for i in range(1, n_obs + 1):
                    obs_date = df["date"].iloc[-i]
                    obs_value = float(df["admissions"].iloc[-i])

                    # 52-week-prior reference date
                    ref_date = obs_date - pd.Timedelta(days=364)
                    ref_value = find_nearest_value(df, ref_date, window_days=14)

                    if ref_value is not None and ref_value > 0:
                        ratio = obs_value / ref_value
                        t = (target_end_date - obs_date).days / 7.0
                        pairs.append((t, ratio))

                if len(pairs) >= 3:
                    # Fit OLS linear regression: ratio = a + b*t
                    t_arr = np.array([p[0] for p in pairs], dtype=np.float64)
                    r_arr = np.array([p[1] for p in pairs], dtype=np.float64)
                    # polyfit degree 1 returns [slope, intercept]
                    coeffs = np.polyfit(t_arr, r_arr, 1)
                    b, a = coeffs
                    # Project to t=0 (the target date)
                    ratio_target = a + b * 0.0
                    ratio_target = float(np.clip(ratio_target, 0.3, 3.0))
                    prediction = S_target * ratio_target
                elif len(pairs) >= 1:
                    # Fewer than 3 pairs: fall back to single most recent ratio
                    # pairs[0] corresponds to i=1, which is the most recent observation
                    ratio_target = float(np.clip(pairs[0][1], 0.3, 3.0))
                    prediction = S_target * ratio_target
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