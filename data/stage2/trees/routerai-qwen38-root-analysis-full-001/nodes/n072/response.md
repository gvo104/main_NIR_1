```python
"""
Weighted recency YoY ratio-trend for weekly US influenza hospital admissions.

Mechanism:
- Computes the seasonal reference S_target for the target week (target_end_date - 364 days),
  searching within ±14 then ±28 days. Falls back to same-month±1 mean, then overall mean.
- For short-lag origins (h <= 4 weeks): computes YoY ratios for up to 10 most recent
  observations. Each ratio is weighted by recency (exp decay) and reference magnitude.
  A weighted least-squares (WLS) linear trend is fitted to (t, ratio) pairs, where t is
  weeks before target. The slope is shrunk by a factor proportional to effective sample
  size to reduce overfitting. The final ratio is a 0.7/0.3 blend of the trend projection
  at t=0 and the weighted mean of the 3 most recent valid ratios, clipped to [0.3, 3].
- For long-lag origins (h > 4 weeks): falls back to pure seasonal naive (S_target).

Applicability:
- Best for origins where the last observation is within ~4 weeks of the target
  and at least 3 observations have valid 52-week-prior references.
- The recency weighting and slope shrinkage reduce variance from noisy early-ratio
  points while preserving upward-ratio momentum during the autumn rise phase.

Deviation from direction: None. Implemented as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def nearest(df, date, window, cutoff=None):
    """
    Find the value in df closest to date within window days.
    If cutoff is provided, only consider rows with date <= cutoff.
    Returns None if no observation exists within the window.
    """
    if cutoff is not None:
        df = df[df["date"] <= cutoff]
    lower = date - pd.Timedelta(days=window)
    upper = date + pd.Timedelta(days=window)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    subset = df[mask]
    if len(subset) == 0:
        return None
    diffs = (subset["date"] - date).abs()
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
        S_target = nearest(df, seasonal_target_date, 14)
        if S_target is None:
            S_target = nearest(df, seasonal_target_date, 28)

        if S_target is None or S_target <= 0:
            # Fallback: mean of observations in target.month-1, target.month, target.month+1 (mod 12)
            target_month = target_end_date.month
            months_in_range = {
                ((target_month - 2) % 12) + 1,
                target_month,
                (target_month % 12) + 1,
            }
            month_mask = df["date"].dt.month.isin(months_in_range)
            subset = df[month_mask]
            if len(subset) > 0:
                S_target = float(subset["admissions"].mean())
            else:
                S_target = float(df["admissions"].mean())

        if S_target is None or S_target <= 0:
            prediction = 0.0
        elif h <= 4:
            # Short-lag: compute YoY ratios for up to 10 most recent rows
            n_obs = min(10, len(df))
            pairs = []  # list of (t, ratio, w) ordered from most recent to oldest

            for i in range(1, n_obs + 1):
                obs_date = df["date"].iloc[-i]
                obs_value = float(df["admissions"].iloc[-i])

                ref_date = obs_date - pd.Timedelta(days=364)
                ref_value = nearest(df, ref_date, 14, cutoff=obs_date)

                if ref_value is not None and ref_value > 0:
                    ratio = obs_value / ref_value
                    t = (target_end_date - obs_date).days / 7.0
                    w = np.exp(-t / 4.0) * ref_value / (ref_value + 500.0)
                    pairs.append((t, ratio, w))

            if len(pairs) >= 3:
                t_arr = np.array([p[0] for p in pairs], dtype=np.float64)
                r_arr = np.array([p[1] for p in pairs], dtype=np.float64)
                w_arr = np.array([p[2] for p in pairs], dtype=np.float64)

                sum_w = float(np.sum(w_arr))
                tbar = float(np.sum(w_arr * t_arr) / sum_w)
                rbar = float(np.sum(w_arr * r_arr) / sum_w)

                # Weighted t variance
                wt_var = float(np.sum(w_arr * (t_arr - tbar) ** 2))

                if wt_var < 1e-10:
                    b = 0.0
                else:
                    b = float(np.sum(w_arr * (t_arr - tbar) * (r_arr - rbar)) / wt_var)

                # Slope shrinkage
                max_w = float(np.max(w_arr))
                shrink_factor = min(1.0, (sum_w / max_w) / 5.0)
                b_shrunk = b * shrink_factor

                # Trend projection to t=0 (intercept of WLS line)
                ratio_trend = rbar - b_shrunk * tbar

                # Static: weighted mean of last 3 valid ratios (most recent 3)
                last3 = pairs[:3]
                static = float(
                    np.sum([p[2] * p[1] for p in last3]) / np.sum([p[2] for p in last3])
                )

                ratio = 0.7 * ratio_trend + 0.3 * static
                ratio = float(np.clip(ratio, 0.3, 3.0))
                prediction = S_target * ratio

            elif len(pairs) >= 1:
                # 1-2 pairs: use the most recent ratio (pairs[0] is most recent)
                ratio = float(np.clip(pairs[0][1], 0.3, 3.0))
                prediction = S_target * ratio
            else:
                # 0 pairs: fall back to pure S_target
                prediction = S_target
        else:
            # Long-lag: pure seasonal naive
            prediction = S_target

    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```