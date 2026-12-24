

```python
"""
Year-over-year ratio scaling for weekly US influenza hospital admissions.

Mechanism:
- Compute lag = (target_end_date - last_observed_date).days.
- If lag <= 28 (short-lag origin):
  1. Select last min(6, len(df)) rows as 'recent'.
  2. For each row, compute analogue_date = row_date - 364 days.
  3. Look up exact date in full history.
  4. For pairs where both values exist and analogue_value > 0: ratio = current / analogue_value.
  5. If >= 3 valid ratios: use median ratio (robust to single outliers).
     Get seasonal_target = value at (target_end_date - 364 days) in history.
     Fallback chain for seasonal_target: exact match, +/-7d closest,
     same-month prev year median, last-52 median.
     prediction = seasonal_target * median_ratio.
  6. If < 3 valid ratios or seasonal_target not found: fall back to damped trend
     (last_value + 0.4 * OLS_slope_on_last_6 * gap_days, clipped at 0).
- If lag > 28 (long-lag origin): use seasonal analogue chain
  (exact match at target-364d, +/-7d, same-month prev year median, last-52 median).
- Clip at 0, ensure finite. If no rows, prediction = 0.

Rationale: During the seasonal rise or decline, the YoY ratio is more stable
than absolute trend extrapolation because both numerator and denominator share
the seasonal shape. The ratio captures relative seasonal strength (this year vs
last year), and multiplying by last year's value at the target date produces a
forecast that respects both the seasonal level and the year-over-year change
in intensity. This avoids the overshoot problem of quadratic/linear trend
extrapolation when the seasonal amplitude varies year-to-year.
"""

import json
import os
import numpy as np
import pandas as pd


def damped_trend_fallback(recent, last_observed_date, target_end_date):
    """Damped linear trend: last_value + 0.4 * slope * gap_days."""
    n = len(recent)
    if n < 3:
        return float(recent.iloc[-1]["admissions"])

    first_date = recent.iloc[0]["date"]
    x = (recent["date"] - first_date).dt.days.values.astype(float)
    y = recent["admissions"].values.astype(float)

    slope, intercept = np.polyfit(x, y, 1)
    last_value = float(recent.iloc[-1]["admissions"])
    gap_days = float((target_end_date - last_observed_date).days)
    prediction = last_value + 0.4 * slope * gap_days
    return max(0.0, prediction)


def get_seasonal_target(df, target_end_date):
    """Get last year's value at target date with fallback chain. Returns None if not found."""
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Fallback 1: Exact match
    exact = df[df["date"] == analogue_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # Fallback 2: Closest date within +/-7 days
    date_diffs = (df["date"] - analogue_date).abs()
    mask = date_diffs <= pd.Timedelta(days=7)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        return float(df.loc[closest_idx, "admissions"])

    # Fallback 3: Median of same month +/-1 month in previous year
    target_month = target_end_date.month
    prev_year = target_end_date.year - 1
    months_in_range = set()
    for offset in [-1, 0, 1]:
        m = (target_month + offset - 1) % 12 + 1
        months_in_range.add(m)

    mask3 = (df["date"].dt.month.isin(months_in_range)) & (
        df["date"].dt.year == prev_year
    )
    candidates3 = df[mask3]
    if len(candidates3) > 0:
        return float(candidates3["admissions"].median())

    # Fallback 4: Median of last 52 rows
    last52 = df.tail(52)
    if len(last52) > 0:
        return float(last52["admissions"].median())

    return None


def long_lag_prediction(df, target_end_date):
    """Annual analogue fallback chain for long-lag origins."""
    result = get_seasonal_target(df, target_end_date)
    if result is not None:
        return result
    return 0.0


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_observed_date = df.iloc[-1]["date"]
        lag = (target_end_date - last_observed_date).days

        if lag <= 28:
            # Short-lag: YoY ratio scaling
            n = min(6, len(df))
            recent = df.tail(n).reset_index(drop=True)

            # Build a date->value lookup for fast exact matching
            date_to_val = dict(zip(df["date"], df["admissions"]))

            # Compute YoY ratios
            ratios = []
            for i in range(len(recent)):
                row_date = recent.iloc[i]["date"]
                current_val = float(recent.iloc[i]["admissions"])
                analogue_date = row_date - pd.Timedelta(days=364)

                # Look up exact date in full history
                if analogue_date in date_to_val:
                    analogue_val = float(date_to_val[analogue_date])
                    if analogue_val > 0:
                        ratios.append(current_val / analogue_val)

            # Get seasonal target (last year's value at target date)
            seasonal_target = get_seasonal_target(df, target_end_date)

            if len(ratios) >= 3 and seasonal_target is not None:
                median_ratio = float(np.median(ratios))
                prediction = seasonal_target * median_ratio
            else:
                # Fallback to damped trend
                prediction = damped_trend_fallback(
                    recent, last_observed_date, target_end_date
                )
        else:
            # Long-lag: annual analogue with fallback chain
            prediction = long_lag_prediction(df, target_end_date)

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```