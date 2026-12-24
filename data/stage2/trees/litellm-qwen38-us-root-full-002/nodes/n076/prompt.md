# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released data overview

history.csv columns: date (Saturday), admissions (nonnegative integer)
Representative released history at the first validation origin:
- issue_date: 2024-09-25
- reference_date: 2024-09-28
- target_end_date: 2024-10-05
- rows: 83
- date range: 2022-10-01 through 2024-04-27

Representative history.csv rows:
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n076. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n037-d000", "hypothesis": "The OLS trend extrapolation on 6 points adds noise that degrades MAE (n037=5269 vs n007=4946). Replacing it with the median of the last 2 observations preserves the seasonal-ratio mechanism while reducing single-week noise and avoiding harmful extrapolation beyond the data. Expected MAE improvement of ~300 points across the 28 short-lag origins.", "implementation_instructions": "1. Read task.json and history.csv as before. Compute lag_days = (target_end_date - last_observed_date).days.\n2. If lag_days <= 28 (short-lag branch):\n   a. Compute analogue_value using the existing fallback chain (exact match at target-364d, ±7d, same-month median of prior year, last-52 median).\n   b. Compute prior_year_date = last_observed_date - 364 days. Find prior_year_value via exact match or ±7d tolerance.\n   c. current_level = median of the last 2 observations (if only 1 obs, use that value; if 0, use 0).\n   d. If prior_year_value is not None and > 0: ratio = current_level / prior_year_value; clamp ratio to [0.3, 3.0]; prediction = analogue_value * ratio.\n   e. Else: prediction = analogue_value.\n3. If lag_days > 28: use the long-lag branch (unchanged from parent).\n4. Clamp prediction to [0, inf), ensure finite. Write to ./working/prediction.json.\nFallback: if fewer than 2 observations, use the single last observation as current_level. If prior_year_value is missing or zero, fall back to analogue_value directly.", "rationale": "n007 (simple last-obs ratio) achieved MAE 4946.14, but n037 (OLS trend extrapolation) degraded to 5269.21. The trend fit on 6 points extrapolates 2 weeks beyond the last observation, amplifying error in rapidly changing influenza seasons. A median of the last 2 points is a minimal robustness improvement over a single point without introducing extrapolation bias.", "title": "Last-2 median seasonal ratio (short-lag)", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-02", "2024-11-09"], "expected": "Short-lag branch (lag=14≤28). current_level = median(1440, 2516) = 1978. prior_year_value at 2023-11-11 = 2776. ratio = 1978/2776 ≈ 0.713. prediction = 4387 × 0.713 ≈ 3127."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5269.209168252822. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Trend-extrapolated seasonal ratio for one-week-ahead influenza hospital admission forecasting.

Mechanism:
1. Compute lag_days = (target_end_date - last_observed_date).days
2. If lag_days <= 28 (short-lag branch):
   - Compute analogue_value using the fallback chain (exact match at target-364d, ±7d,
     same-month median of prior year, last-52 median).
   - Find prior-year counterpart of last observation (last_date - 364d, exact or ±7d).
   - Take the last min(6, n) observations and fit OLS linear regression of admissions
     on week-index (0-based from the first of these observations).
   - Extrapolate to the week-index corresponding to target_end_date:
     x_target = (target_end_date - first_trend_date).days / 7.
   - If extrapolated value is negative, clamp to 0.
   - prediction = analogue_value * (trend_projected / prior_year_value).
   - Fallback: if fewer than 3 observations available for trend, use last_obs_value directly.
   - If prior_year_value is not found or is 0, use analogue_value.
3. If lag_days > 28 (long-lag branch):
   - For k=1,2,3: anchor_date = target_end_date - 364*k days
   - Find admission value at anchor_date (exact or within 7 days).
   - For each found finite nonnegative value, assign weight 0.6^(k-1).
   - If total weight > 0: prediction = sum(w*v) / sum(w)
   - Otherwise: fall back to the analogue_value chain.
4. Clamp to [0, inf), ensure finite.

Applicability: The trend extrapolation is most beneficial when admissions are in a
strong upswing or downswing (e.g., early flu season ramp-up), where the last observed
value underestimates (or overestimates) the true target-week level.

Deviation: None from the planner direction. The OLS is computed manually (slope and
intercept via standard formulas) to avoid unnecessary dependency overhead.
"""

import json
import os
import math
import numpy as np
import pandas as pd


def find_value_near_date(df, target_date, tolerance_days=7):
    """Find value at target_date using exact match or within ±tolerance_days."""
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=tolerance_days)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        return float(df.loc[closest_idx, "admissions"])
    return None


def find_analogue_value(df, target_end_date):
    """Find the annual analogue value with full fallback chain."""
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Fallback 1: Exact match
    exact = df[df["date"] == analogue_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # Fallback 2: Closest date within ±7 days
    date_diffs = (df["date"] - analogue_date).abs()
    mask = date_diffs <= pd.Timedelta(days=7)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        return float(df.loc[closest_idx, "admissions"])

    # Fallback 3: Median of rows in same calendar month ±1 month of previous year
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
    return float(last52["admissions"].median())


def fit_trend_extrapolate(df, target_end_date, max_window=6):
    """
    Fit OLS linear regression on last min(max_window, n) observations
    and extrapolate to target_end_date.
    Returns the extrapolated value (clamped to >= 0).
    If fewer than 3 observations, returns None.
    """
    n = len(df)
    window = min(max_window, n)
    if window < 3:
        return None

    recent = df.tail(window).reset_index(drop=True)
    dates = recent["date"].values
    values = recent["admissions"].values.astype(float)

    first_trend_date = pd.Timestamp(dates[0])
    target_ts = pd.Timestamp(target_end_date)

    # Week indices: 0-based from first observation
    x = np.array([(pd.Timestamp(d) - first_trend_date).days / 7.0 for d in dates])
    y = values

    # OLS: y = a + b*x
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    Sxx = np.sum((x - x_mean) ** 2)
    Sxy = np.sum((x - x_mean) * (y - y_mean))

    if Sxx < 1e-12:
        # All x values identical (shouldn't happen with weekly data)
        return float(y[-1])

    b = Sxy / Sxx
    a = y_mean - b * x_mean

    # Extrapolate to target date
    x_target = (target_ts - first_trend_date).days / 7.0
    predicted = a + b * x_target

    if predicted < 0:
        predicted = 0.0

    return float(predicted)


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute lag between last observation and target
    last_observed_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 28:
        # Short-lag branch: trend-extrapolated seasonal ratio
        analogue_value = find_analogue_value(df, target_end_date)

        prior_year_date = last_observed_date - pd.Timedelta(days=364)
        prior_year_value = find_value_near_date(df, prior_year_date, tolerance_days=7)

        last_obs_value = float(df["admissions"].iloc[-1])

        # Try trend extrapolation
        trend_projected = fit_trend_extrapolate(df, target_end_date, max_window=6)

        if trend_projected is not None:
            current_level = trend_projected
        else:
            # Fallback: fewer than 3 observations, use last_obs_value
            current_level = last_obs_value

        if prior_year_value is not None and prior_year_value > 0:
            ratio = current_level / prior_year_value
            prediction = analogue_value * ratio
        else:
            prediction = analogue_value
    else:
        # Long-lag branch: multi-year seasonal anchor (unchanged from parent)
        total_weight = 0.0
        weighted_sum = 0.0

        for k in range(1, 4):
            anchor_date = target_end_date - pd.Timedelta(days=364 * k)
            value = find_value_near_date(df, anchor_date, tolerance_days=7)

            if value is not None and math.isfinite(value) and value >= 0:
                w = 0.6 ** (k - 1)
                total_weight += w
                weighted_sum += w * value

        if total_weight > 0:
            prediction = weighted_sum / total_weight
        else:
            # Fallback to analogue chain
            prediction = find_analogue_value(df, target_end_date)

    # Ensure nonnegative and finite
    prediction = float(prediction)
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

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
