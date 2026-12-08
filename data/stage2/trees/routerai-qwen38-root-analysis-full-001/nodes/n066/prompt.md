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

sample_id: n066. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n032-d000", "hypothesis": "A single last-observation ratio is a noisy estimate of the YoY intensity factor. Averaging ratios from the last 5 observations with exponential weighting (half-life 2 weeks) reduces variance in the ratio estimate, yielding a more stable forecast on the 28 short-lag origins where the parent's single-point ratio can overshoot or undershoot due to weekly noise.", "implementation_instructions": "For short-lag origins (lag_days ≤ 28):\n1. For each of the last K=min(5, len(df)) observations (oldest to newest), compute counterpart_date = obs_date - 364 days. Find admissions within ±14 days (widen to ±28 if empty). If found and mean > 0, compute ratio_i = obs_value / counterpart_mean.\n2. Assign exponential weights w_i = 0.5^((K-1-i)/2) where i=0 is oldest. If fewer than 2 valid ratios, fall back to the parent's single-point ratio (last obs only). If zero valid ratios, use persistence.\n3. weighted_ratio = sum(w_i * ratio_i) / sum(w_i).\n4. target_seasonal_date = target_end_date - 364 days. Find observations within ±14 days (widen to ±28). target_seasonal_ref = their mean. If none found or mean ≤ 0, use persistence.\n5. forecast = weighted_ratio * target_seasonal_ref. If not finite or negative, use persistence.\nFor long-lag origins (lag_days > 28): retain the parent's smoothed seasonal reference logic unchanged (±14d mean, ±28d, same-month±1, overall mean).", "rationale": "In the short_lag fixed input, the last observation (2024-11-09, 2516) sits on a steep rise (287→261→548→1070→1440→2516). The single-point ratio 2516/2776≈0.906 is computed from one noisy point on an accelerating curve. Prior observations (1440, 1070, 548) each have their own YoY counterpart and ratio; pooling them with recency weighting gives a more robust intensity estimate that is less sensitive to a single week's deviation.", "title": "Multi-point weighted ratio-scaled seasonal for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Forecast is positive and finite; weighted ratio is within [0.7, 1.2] (each individual ratio from these dates to their 364-day counterparts is near 1, so the weighted average stays in this band); forecast ≈ weighted_ratio × 4387, expected in range [3000, 5300]."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 4881.30603700734. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Ratio-scaled seasonal reference for short-lag origins.

Mechanism:
- For short-lag origins (lag_days <= 28):
  1. Compute seasonal_counterpart_date = last_obs_date - 364 days.
  2. Find observations within ±14 days of seasonal_counterpart_date (widen to ±28 if needed).
  3. Compute ratio = last_obs / mean(counterpart_observations).
  4. Compute target_seasonal_date = target_end_date - 364 days.
  5. Find observations within ±14 days of target_seasonal_date (widen to ±28 if needed).
  6. forecast = ratio * mean(target_seasonal_observations).
  Fallback: if no counterpart found or its mean is zero/non-finite, use persistence.
           if no target seasonal ref found, use persistence.
- For long-lag origins (lag_days > 28):
  Retain parent's smoothed seasonal reference logic (mean within ±14 days of
  52-week-prior target date, with fallback hierarchy: ±28 days, same month ±1,
  overall mean).

Rationale: The ratio of the last observation to its year-ago counterpart captures
the year-over-year intensity shift. Scaling the target's seasonal reference by
this ratio accounts for the ongoing trajectory (e.g., rising toward peak) while
anchoring to the seasonal pattern. This is most impactful when the flu is in an
active phase and pure persistence under- or over-predicts relative to the seasonal
level.

Applicability: Best when the seasonal pattern is stable year-over-year and the
current season's intensity differs from last year's by a consistent multiplicative
factor.
"""

import json
import os
import numpy as np
import pandas as pd


def _find_observations_near_date(
    df, target_date, primary_window=14, secondary_window=28
):
    """Find admissions series near a target date, widening window if needed."""
    date_diff = (df["date"] - target_date).abs()

    # Primary window
    mask = date_diff <= pd.Timedelta(days=primary_window)
    if mask.any():
        return df.loc[mask, "admissions"]

    # Secondary (widened) window
    mask = date_diff <= pd.Timedelta(days=secondary_window)
    if mask.any():
        return df.loc[mask, "admissions"]

    return None


def _short_lag_ratio_forecast(df, last_obs_date, last_obs_value, target_end_date):
    """Ratio-scaled seasonal reference for short-lag origins."""
    persistence = last_obs_value

    # Step 1: Find seasonal counterpart of last observation (last_obs_date - 364d)
    seasonal_counterpart_date = last_obs_date - pd.Timedelta(days=364)
    counterpart_obs = _find_observations_near_date(
        df, seasonal_counterpart_date, primary_window=14, secondary_window=28
    )

    if counterpart_obs is None or len(counterpart_obs) == 0:
        return persistence

    counterpart_mean = float(counterpart_obs.mean())
    if counterpart_mean <= 0 or not np.isfinite(counterpart_mean):
        return persistence

    ratio = last_obs_value / counterpart_mean

    # Step 2: Find target seasonal reference (target_end_date - 364d)
    target_seasonal_date = target_end_date - pd.Timedelta(days=364)
    target_seasonal_obs = _find_observations_near_date(
        df, target_seasonal_date, primary_window=14, secondary_window=28
    )

    if target_seasonal_obs is None or len(target_seasonal_obs) == 0:
        return persistence

    target_seasonal_ref = float(target_seasonal_obs.mean())
    if not np.isfinite(target_seasonal_ref) or target_seasonal_ref < 0:
        return persistence

    forecast = ratio * target_seasonal_ref

    if not np.isfinite(forecast) or forecast < 0:
        return persistence

    return forecast


def _long_lag_seasonal_forecast(df, target_end_date):
    """Smoothed seasonal reference for long-lag origins (parent logic unchanged)."""
    seasonal_date = target_end_date - pd.Timedelta(days=364)
    date_diff = (df["date"] - seasonal_date).abs()

    # Step 1: Mean within ±14 days
    within_14 = date_diff <= pd.Timedelta(days=14)
    if within_14.any():
        return float(df.loc[within_14, "admissions"].mean())

    # Step 2: Mean within ±28 days
    within_28 = date_diff <= pd.Timedelta(days=28)
    if within_28.any():
        return float(df.loc[within_28, "admissions"].mean())

    # Step 3: Mean of same month ± 1 month (any year)
    target_month = target_end_date.month
    valid_months = set()
    for dm in [-1, 0, 1]:
        m = (target_month - 1 + dm) % 12 + 1
        valid_months.add(m)

    month_mask = df["date"].dt.month.isin(valid_months)
    if month_mask.any():
        return float(df.loc[month_mask, "admissions"].mean())

    # Step 4: Overall mean
    return float(df["admissions"].mean())


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Handle empty history
    if df.empty:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: ratio-scaled seasonal reference
            prediction = _short_lag_ratio_forecast(
                df, last_obs_date, last_obs_value, target_end_date
            )
        else:
            # Long-lag: smoothed seasonal reference (parent logic)
            prediction = _long_lag_seasonal_forecast(df, target_end_date)

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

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
