

```python
"""
Additive seasonal ETS with multi-year seasonal fallback.

Mechanism:
  - Compute gap_days = (target_end_date - last_date).days
  - If gap_days <= 28 (short-lag branch):
    Use parent's stabilized seasonal ratio with geometric mean persistence blend.
  - If gap_days > 28 (long-lag branch):
    Build multi-year same-calendar analogs:
      For k=1,2,... while target_end_date - 364*k >= first_date - 14 days:
        Find closest row within 14 days of target_end_date - 364*k
        Collect the admissions value
      seasonal_median = median of collected analogs
      Fallbacks if no analogs: median of target-month rows, else median of last 52, else last_val
  - If len(history) >= 104:
    Fit additive seasonal ETS (period=52, no trend, initialization_method='estimated')
    Forecast h_weeks = max(1, round(gap_days/7))
    If successful: prediction = 0.5 * ETS_forecast + 0.5 * fallback
  - Otherwise: prediction = fallback
  - Force finite nonnegative output.

Applicability:
  - Short gaps (<=28 days): Robust seasonal ratio from parent works well.
  - Long gaps (>28 days): Multi-year median is more stable than single last-year value,
    reducing MAE on 161-203 day origins where only partial history is available.
  - Long histories (>=104 rows): ETS captures seasonal pattern, blended with fallback
    for robustness against long forecast horizons.

Deviation: None material from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def compute_parent_short(df, target_end_date, last_date, last_val):
    """Parent's short-lag formula: stabilized seasonal ratio with geometric mean."""
    target_last_year = target_end_date - pd.Timedelta(days=364)

    diffs_seasonal = (df["date"] - target_last_year).abs()
    idx_seasonal = diffs_seasonal.idxmin()
    seasonal_val = float(df["admissions"].iloc[idx_seasonal])

    last_obs_last_year = last_date - pd.Timedelta(days=364)
    diffs_recent = (df["date"] - last_obs_last_year).abs()
    idx_recent = diffs_recent.idxmin()
    recent_last_year = float(df["admissions"].iloc[idx_recent])

    if recent_last_year > 0:
        last_ratio = last_val / recent_last_year
    else:
        last_ratio = 1.0

    prev_current_date = last_date - pd.Timedelta(days=7)
    diffs_prev = (df["date"] - prev_current_date).abs()
    idx_prev = diffs_prev.idxmin()
    prev_current = float(df["admissions"].iloc[idx_prev])
    prev_current_actual_date = df["date"].iloc[idx_prev]

    prev_last_year_date = prev_current_actual_date - pd.Timedelta(days=364)
    diffs_prev_ly = (df["date"] - prev_last_year_date).abs()
    idx_prev_ly = diffs_prev_ly.idxmin()
    prev_last_year = float(df["admissions"].iloc[idx_prev_ly])

    ratio_list = [last_ratio, 1.0]
    if prev_last_year > 0:
        prev_ratio = prev_current / prev_last_year
        ratio_list.append(prev_ratio)

    ratio_list = [max(0.25, min(4.0, r)) for r in ratio_list]
    ratio_list_sorted = sorted(ratio_list)
    n = len(ratio_list_sorted)
    if n % 2 == 1:
        robust_ratio = ratio_list_sorted[n // 2]
    else:
        robust_ratio = (ratio_list_sorted[n // 2 - 1] + ratio_list_sorted[n // 2]) / 2.0

    seasonal_pred = seasonal_val * robust_ratio
    return (max(seasonal_pred, 0.0) * max(last_val, 1.0)) ** 0.5


def compute_seasonal_median(df, target_end_date, first_date, last_val):
    """Multi-year same-calendar analog median for long-lag branch."""
    analogs = []
    k = 1
    while True:
        target_date_k = target_end_date - pd.Timedelta(days=364 * k)
        if target_date_k < first_date - pd.Timedelta(days=14):
            break
        diffs = (df["date"] - target_date_k).abs()
        idx = diffs.idxmin()
        min_diff = diffs.loc[idx]
        if min_diff <= pd.Timedelta(days=14):
            analogs.append(float(df["admissions"].iloc[idx]))
        k += 1

    if analogs:
        return float(np.median(analogs))

    # Fallback: median of target-month rows
    target_month = target_end_date.month
    month_mask = df["date"].dt.month == target_month
    if month_mask.any():
        return float(df["admissions"][month_mask].median())

    # Fallback: median of last 52 values
    if len(df) >= 52:
        return float(df["admissions"].iloc[-52:].median())

    # Fallback: last_val
    return last_val


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])
    first_date = df["date"].iloc[0]

    gap_days = (target_end_date - last_date).days
    h_weeks = max(1, int(round(gap_days / 7)))

    # Determine fallback
    if gap_days <= 28:
        fallback = compute_parent_short(df, target_end_date, last_date, last_val)
    else:
        fallback = compute_seasonal_median(df, target_end_date, first_date, last_val)

    # Try ETS if enough data
    pred_ets = None
    if len(df) >= 104:
        try:
            model = ExponentialSmoothing(
                df["admissions"].values.astype(float),
                trend=None,
                seasonal="add",
                seasonal_periods=52,
                initialization_method="estimated"
            )
            fit = model.fit()
            forecast = fit.forecast(h_weeks)
            if np.all(np.isfinite(forecast)):
                pred_ets = max(0.0, float(forecast[-1]))
        except Exception:
            pred_ets = None

    # Combine
    if pred_ets is not None:
        prediction = 0.5 * pred_ets + 0.5 * fallback
    else:
        prediction = fallback

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = last_val if np.isfinite(last_val) else 0.0
    prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```