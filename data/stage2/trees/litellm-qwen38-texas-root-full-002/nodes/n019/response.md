

```python
#!/usr/bin/env python3
"""
Damped ratio for long-lag seasonal prediction of weekly Texas influenza hospital admissions.

Mechanism:
- Compute the seasonal analogue (prior-year anchor scaled by current/prior ratio) as in the parent.
- When lag_days > 100, the ratio of current level to prior-year level is unreliable because
  seasonal dynamics shift over months. Damp the ratio toward 1.0 using:
    damping_factor = max(0.3, 1.0 - 0.003 * lag_days)
    damped_ratio = 1.0 + (ratio - 1.0) * damping_factor
  This produces a more conservative prediction less sensitive to noise in a single comparison.
- When lag_days <= 100, use the undamped ratio (same as parent).
- Fit an OLS linear trend to the last min(8, n) rows and project to target date.
- If lag_days <= 30 and trend is available: blend 50/50 with seasonal prediction.
- If lag_days > 30: use seasonal prediction only.
- Fallbacks: if target_anchor is None, use median of rows near prior-year date; if that
  window is empty, use median of all admissions. Clip final prediction to 0.

Check trace (long_lag case):
  last_date=2024-04-27, latest=150, target_end=2024-11-16, lag=203 days
  target_anchor: nearest to 2023-11-16 -> 2023-11-18 (373)
  recent_anchor: nearest to 2023-04-27 -> 2023-04-29 (110)
  ratio = 150/110 ≈ 1.3636
  damping_factor = max(0.3, 1.0 - 0.003*203) = max(0.3, 0.391) = 0.391
  damped_ratio = 1.0 + 0.3636*0.391 ≈ 1.1422
  seasonal_pred = 373 * 1.1422 ≈ 426.0
  Since lag > 30, prediction = seasonal_pred ≈ 426.0
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_row(df, target_date, tolerance_days=7):
    """Find the row in df whose date is nearest to target_date within tolerance_days."""
    if df.empty:
        return None
    diffs = (df["date"] - target_date).abs()
    idx = diffs.idxmin()
    if diffs[idx] <= pd.Timedelta(days=tolerance_days):
        return df.loc[idx]
    return None


def compute_seasonal_pred(df, target_end_date, last_date, latest_admission, lag_days):
    """
    Compute the seasonal analogue prediction with damped ratio for long lags.
    """
    # Find target_anchor: nearest row to target_end_date - 365 (or 364/366)
    target_anchor = None
    for offset in (365, 364, 366):
        target_date = target_end_date - pd.Timedelta(days=offset)
        target_anchor = find_nearest_row(df, target_date, tolerance_days=7)
        if target_anchor is not None:
            break

    # Find recent_anchor: nearest row to last_date - 365 (or 364/366)
    recent_anchor = None
    for offset in (365, 364, 366):
        recent_date = last_date - pd.Timedelta(days=offset)
        recent_anchor = find_nearest_row(df, recent_date, tolerance_days=7)
        if recent_anchor is not None:
            break

    if target_anchor is not None and recent_anchor is not None:
        target_anchor_value = float(target_anchor["admissions"])
        recent_anchor_value = float(recent_anchor["admissions"])

        if recent_anchor_value > 0:
            ratio = latest_admission / recent_anchor_value
            if np.isfinite(ratio) and 0.1 <= ratio <= 5.0:
                if lag_days > 100:
                    # Damp the ratio toward 1.0 for long lags
                    damping_factor = max(0.3, 1.0 - 0.003 * lag_days)
                    damped_ratio = 1.0 + (ratio - 1.0) * damping_factor
                    return target_anchor_value * damped_ratio
                else:
                    return target_anchor_value * ratio
            else:
                # Ratio out of bounds: use target_anchor directly
                return target_anchor_value
        else:
            # Zero denominator: use target_anchor directly
            return target_anchor_value
    elif target_anchor is not None:
        return float(target_anchor["admissions"])
    else:
        # No prior-year anchor found: use median of rows near the prior-year date
        ref_date = target_end_date - pd.Timedelta(days=365)
        window = df[
            (df["date"] >= ref_date - pd.Timedelta(days=28))
            & (df["date"] <= ref_date + pd.Timedelta(days=28))
        ]
        if not window.empty:
            return float(window["admissions"].median())
        else:
            return float(df["admissions"].median())


def compute_trend_pred(df, target_end_date, last_date):
    """
    Fit OLS linear trend to the last min(8, n) rows and project to target date.
    Returns None if fewer than 4 rows are available.
    """
    n = len(df)
    trend_n = min(8, n)

    if trend_n < 4:
        return None

    trend_df = df.iloc[-trend_n:].reset_index(drop=True)
    x = np.arange(trend_n, dtype=float)
    y = trend_df["admissions"].values.astype(float)

    # OLS linear fit: y = slope * x + intercept
    slope, intercept = np.polyfit(x, y, 1)

    # Target week index: the last row is at index trend_n - 1,
    # the target is lag_days/7 weeks beyond that.
    lag_days = (target_end_date - last_date).days
    target_week_index = (trend_n - 1) + lag_days / 7.0

    trend_pred = intercept + slope * target_week_index

    # Clip negative projections to 0
    if trend_pred < 0:
        trend_pred = 0.0

    return trend_pred


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_date).days

        # Compute seasonal prediction (with damped ratio for long lags)
        seasonal_pred = compute_seasonal_pred(
            df, target_end_date, last_date, latest_admission, lag_days
        )

        # Compute trend prediction (may be None if insufficient data)
        trend_pred = compute_trend_pred(df, target_end_date, last_date)

        # Blend: use trend only when lag is short and trend is available
        if trend_pred is not None and lag_days <= 30:
            prediction = 0.5 * trend_pred + 0.5 * seasonal_pred
        else:
            prediction = seasonal_pred

        prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```