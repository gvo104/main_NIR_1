# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n023. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n010-d001", "hypothesis": "Adding the median of the last 4 week-over-week changes to the last observed value captures directional momentum more robustly than a linear trend (which is sensitive to outliers in the window) while remaining more responsive than pure persistence. The median is less affected by a single anomalous week than the mean or a fitted slope.", "implementation_instructions": "Read task.json and history.csv as before. Compute lag_days. If lag_days <= 28: take the last min(5, len) observations. If fewer than 2 observations, use persistence (last value). Otherwise compute weekly changes as successive differences of the last 5 values (giving up to 4 changes). Take the median of these changes. Set forecast = last_value + median_change. Clamp to max(0, forecast). If lag_days > 28: keep the existing annual analogue logic unchanged. Fallback: if history has fewer than 2 rows, forecast = last value or 0.0 if empty.", "rationale": "In the short_lag case, recent values are 2, 1, 5, 12, 27, 34 showing clear upward momentum. Pure persistence (34) ignores this momentum; the 6-week linear trend (45) over-weights the large 12→27 jump. The median of the last 4 weekly changes [4, 7, 15, 7] is 7, giving a forecast of 41 that captures momentum without overshooting.", "title": "Median-change momentum for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "Forecast equals 41: last value 34 plus median of the last 4 weekly changes [4,7,15,7] which is 7, confirming the median-change momentum branch."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 278.88789115646256. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Lag-adaptive linear trend / seasonal switch for weekly Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short-lag branch): Fit a linear trend on the last min(6, len) weeks
  and extrapolate to the target date. This captures directional momentum (rising/falling)
  during active flu season, reducing under-prediction on the rising phase and
  over-prediction on the declining phase.
  - x = 0, 1, ..., N-1 for the last N observations.
  - Fit y = a + b*x via least squares (np.polyfit degree 1).
  - target_x = (N-1) + lag_days / 7.0
  - forecast = max(0, a + b * target_x)
  - Fallback to persistence if N < 3 or slope/intercept is non-finite.
- If lag_days > 28 (long-lag branch): Use the annual analogue (target_end_date - 364 days)
  with the same fallback chain as the parent.

Clamp to max(0, forecast). Fallback: if history is empty, forecast = 0.0.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: empty history
    if len(df) == 0:
        forecast = 0.0
    else:
        last_observed_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_observed_date).days

        if lag_days <= 28:
            # Short-lag branch: linear trend extrapolation
            N = min(6, len(df))
            recent = df.iloc[-N:]
            y = recent["admissions"].values.astype(float)
            x = np.arange(N, dtype=float)

            if N < 3:
                # Fallback to persistence
                forecast = float(df["admissions"].iloc[-1])
            else:
                # Fit linear regression y = a + b*x
                coeffs = np.polyfit(x, y, 1)
                b = coeffs[0]
                a = coeffs[1]

                if not np.isfinite(b) or not np.isfinite(a):
                    # Fallback to persistence
                    forecast = float(df["admissions"].iloc[-1])
                else:
                    target_x = (N - 1) + lag_days / 7.0
                    forecast = a + b * target_x
                    forecast = max(0.0, forecast)
        else:
            # Long-lag branch: annual analogue logic
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()

            forecast = None

            # Try ±7 days first
            mask_7 = date_diffs <= pd.Timedelta(days=7)
            if mask_7.any():
                candidates = df[mask_7]
                closest_idx = (candidates["date"] - anchor).abs().idxmin()
                forecast = float(df.loc[closest_idx, "admissions"])
            else:
                # Try ±14 days
                mask_14 = date_diffs <= pd.Timedelta(days=14)
                if mask_14.any():
                    candidates = df[mask_14]
                    closest_idx = (candidates["date"] - anchor).abs().idxmin()
                    forecast = float(df.loc[closest_idx, "admissions"])
                else:
                    # Fallback: median of observations in the same month of the prior year
                    target_month = target_end_date.month
                    prior_year = target_end_date.year - 1

                    month_mask = (df["date"].dt.month == target_month) & (
                        df["date"].dt.year == prior_year
                    )
                    if month_mask.any():
                        forecast = float(df.loc[month_mask, "admissions"].median())
                    else:
                        # Last resort: overall median
                        forecast = float(df["admissions"].median())

    # Clamp to nonnegative
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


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
