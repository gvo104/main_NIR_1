# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n055. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n026-d001", "hypothesis": "The single-point seasonal naive is sensitive to week-to-week noise in the prior year. Averaging the 3 closest weeks around target-364 with inverse-distance weights reduces variance in the seasonal estimate. This particularly benefits the 7 long-lag origins (161-203 days) where seasonal naive is the sole predictor. Expected 1-5 MAE improvement on long-lag origins with neutral-to-positive effect on short-lag.", "implementation_instructions": "1. Read ./input/task.json for target_end_date and ./input/history.csv (parse dates, sort by date). 2. Compute target_lag_days = (target_end_date - last_obs_date).days. 3. Compute smoothed_seasonal: (a) target_minus_52w = target_end_date - 364 days. (b) Compute date_diff for each row: abs((row_date - target_minus_52w).days). (c) Sort rows by date_diff ascending; take the top 3 rows. (d) If the closest row is within ±21 days: compute weighted average with weights w_i = 1/(1 + diff_i/7.0) for each of the 3 rows, where diff_i is the absolute day difference. smoothed_seasonal = sum(w_i * val_i) / sum(w_i). (e) If no row within ±21 days: fall back to parent logic (mean of nearest rows on either side of target_minus_52w, or day-of-year matching with ±10 day wrap if len(df)<53). (f) If len(df) < 3: smoothed_seasonal = mean of all admissions. 4. If target_lag_days <= 28 and len(df) >= 3: (a) Fit OLS to last min(6,len(df)) rows. (b) trend_1step = intercept + slope * n. (c) prediction = 0.8 * trend_1step + 0.2 * smoothed_seasonal. (d) If smoothed_seasonal is None (should not happen with fallback), use trend_1step. 5. If target_lag_days > 28: prediction = smoothed_seasonal. If None, use mean of all admissions. 6. Fallback: if len(df) < 3, prediction = mean of all admissions. 7. Clamp: prediction = max(0.0, prediction). If not finite, set to 0.0. 8. Write {\"prediction\": prediction} to ./working/prediction.json.", "rationale": "The parent uses a single row for the seasonal reference. With up to 7-day calendar gaps in the data, the closest row may be offset by several days from the ideal reference. The 7 long-lag origins rely entirely on this single-point estimate, making them vulnerable to noise from one anomalous week.", "title": "Smoothed Multi-Week Seasonal Anchor", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "Long-lag branch taken (target_lag_days=203>28). Seasonal anchor is a weighted average of rows near 2023-11-18 (admissions=360). Prediction should be close to 360, within ±60 of that value, reflecting the smoothed multi-week estimate."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 511.4208163265307. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Blend Linear Trend with Seasonal Naive for Short-Lag Origins

Mechanism:
- When the target date is within 28 days of the last observation (short-lag,
  target_lag_days <= 28) and at least 3 observations are available:
  1. Compute trend_pred: fit OLS to the last min(6, len(df)) observations,
     extrapolate to predict_x = n + (steps - 1) where steps = max(1, target_lag_days // 7).
  2. Compute seasonal_naive: find the row closest to (target_end_date - 364 days)
     with ±14 day tolerance. If found within tolerance, use its value. Otherwise,
     use the mean of the nearest rows on either side. If history has fewer than 53
     rows, use day-of-year matching with ±10 day wrap-around tolerance.
  3. prediction = 0.5 * trend_pred + 0.5 * seasonal_naive.
  Fallback: if seasonal_naive cannot be computed (no matching row at all),
  use trend_pred alone.

- When the target date is more than 28 days from the last observation (long-lag),
  retain the parent's seasonal naive logic unchanged.

- If fewer than 3 rows available, use the mean of all rows.

Applicability:
- The blend dampens the overshoot of linear trend extrapolation during flu
  peak/decline by anchoring with the prior-year same-calendar-position value.
- This is particularly effective on short-lag origins where the parent's
  2-step extrapolation can be too aggressive.

Deviation from planner direction: None. The implementation follows the
direction exactly.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def compute_seasonal_naive(df, target_end_date):
    """Compute seasonal naive prediction from history. Returns None if not computable."""
    if len(df) == 0:
        return None

    target_minus_52w = target_end_date - timedelta(days=364)

    if len(df) >= 53:
        # Main path: find the row closest to target_minus_52w
        date_diff_days = (df["date"] - target_minus_52w).dt.days.abs()
        closest_idx = date_diff_days.idxmin()
        closest_diff = int(date_diff_days.loc[closest_idx])

        if closest_diff <= 14:
            return float(df.loc[closest_idx, "admissions"])
        else:
            # No row within ±14 days: use mean of nearest rows on either side
            before = df[df["date"] < target_minus_52w]
            after = df[df["date"] > target_minus_52w]

            if len(before) > 0 and len(after) > 0:
                val_before = float(before.iloc[-1]["admissions"])
                val_after = float(after.iloc[0]["admissions"])
                return (val_before + val_after) / 2.0
            elif len(before) > 0:
                return float(before.iloc[-1]["admissions"])
            elif len(after) > 0:
                return float(after.iloc[0]["admissions"])
            else:
                return None
    else:
        # Fallback for shorter history: day-of-year matching with wrap-around
        target_doy = target_end_date.dayofyear
        df_doy = df["date"].dt.dayofyear
        doy_diff = (df_doy - target_doy).abs()
        doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

        mask = doy_diff_wrapped <= 10
        if mask.sum() > 0:
            return float(df.loc[mask, "admissions"].mean())
        else:
            return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_obs_date = df["date"].iloc[-1]
    target_lag_days = (target_end_date - last_obs_date).days

    if target_lag_days <= 28 and len(df) >= 3:
        # Short-lag: blend trend with seasonal naive
        n = min(6, len(df))
        recent = df.iloc[-n:]
        y = recent["admissions"].values.astype(float)
        x = np.arange(n, dtype=float)

        # OLS: y = intercept + slope * x
        slope, intercept = np.polyfit(x, y, 1)

        # Corrected horizon: extrapolate to match target_end_date
        steps = max(1, target_lag_days // 7)
        predict_x = n + (steps - 1)
        trend_pred = intercept + slope * predict_x

        # Compute seasonal naive
        seasonal_naive = compute_seasonal_naive(df, target_end_date)

        if seasonal_naive is not None:
            prediction = 0.5 * trend_pred + 0.5 * seasonal_naive
        else:
            prediction = trend_pred
    else:
        # Long-lag or insufficient data: seasonal naive (parent logic unchanged)
        if len(df) >= 3:
            seasonal_naive = compute_seasonal_naive(df, target_end_date)
            if seasonal_naive is not None:
                prediction = seasonal_naive
            else:
                prediction = float(df["admissions"].mean())
        else:
            # Fewer than 3 rows (shouldn't occur given data ranges)
            prediction = float(df["admissions"].mean())

    # Enforce nonnegative and finite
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

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
