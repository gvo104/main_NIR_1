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

sample_id: n063. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n030-d001", "hypothesis": "A single-observation ratio (v2/v1) is sensitive to weekly noise in either v1 or v2. Averaging the last two observations and the two corresponding last-year observations produces a smoother ratio that better estimates the true seasonal trajectory, reducing variance on the 28 short-lag origins (80% of MAE) without biasing the mean.", "implementation_instructions": "For origins with lag_days ≤ 28: (1) Take the last 2 observations: obs_recent = [value at last_obs_date, value at last_obs_date − 7 days]. If only 1 observation exists, fall back to the parent's single-point ratio. (2) For each of the 2 recent observation dates d_i, find v1_i = closest obs to (d_i − 364 days) within 21 days. (3) For each of the 2 recent observation dates d_i, find v2_i = closest obs to (d_i + lag_days − 364 days) within 21 days, where lag_days = (target_end_date − last_obs_date).days. (4) Compute mean_v1 = mean of available v1_i values (where v1_i is not None and > 0); mean_v2 = mean of available v2_i values. (5) If mean_v1 > 0 and mean_v2 is not None: ratio = mean_v2 / mean_v1 clipped to [0.2, 5.0]; prediction = mean(obs_recent) × ratio. (6) Fallback: if fewer than 2 valid v1 or v2 values, use the parent's single-point ratio. If that also fails, use persistence. For lag_days > 28: retain the parent's seasonal-naive logic unchanged. Deterministic, no new inputs.", "rationale": "The parent uses only the single last observation (last_obs_value) and a single ratio of two last-year points. For the short_lag case, the last two observations are 2024-11-09 (2516) and 2024-11-02 (1440), averaging to 1978, versus the single last value of 2516. The corresponding last-year dates (2023-11-11 and 2023-11-04) would provide two v1 values to average, and the two last-year target dates (2023-11-25 and 2023-11-18) would provide two v2 values. The calendar_rows confirm 2023-11-25=4387 and 2023-11-11=2776 are available. Smoothing the ratio over two weeks reduces the impact of a single anomalous week on either side.", "title": "Two-week smoothed seasonal ratio for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-11"], "expected": "Uses 2-point smoothed ratio: mean_recent = (2516+1440)/2 = 1978; v1 values from 2023-11-11 (2776) and 2023-11-04 (looked up in history); v2 values from 2023-11-25 (4387) and 2023-11-18 (looked up); prediction = 1978 × smoothed_ratio, which differs from the parent's 2516 × single_ratio"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 4946.142151755334. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal ratio adjustment for short-lag origins.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 28: Use seasonal ratio adjustment.
  - seasonal_last_date = last_obs_date - 364 days
  - seasonal_target_date = target_end_date - 364 days
  - v1 = observation closest to seasonal_last_date (within 21 days)
  - v2 = observation closest to seasonal_target_date (within 21 days)
  - If v1 > 0 and v2 found: ratio = v2/v1, clipped to [0.2, 5]
    prediction = last_obs_value * ratio
  - Fallback: persistence (last_obs_value) if v1 not found, v1 == 0, or v2 not found
- If lag_days > 28: Use seasonal naive (same as parent).

Applicability: For the 28 short-lag origins (14-day lag), this captures
seasonal acceleration/deceleration that pure persistence misses.
For long-lag origins, the seasonal naive approach anchors to the correct
seasonal level.

Deviation: None. Implements the direction as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_obs(df, target_date, max_days=21):
    """Find the observation in df closest to target_date within max_days.
    Returns the admissions value or None if no observation is within range."""
    date_diff = (df["date"] - target_date).abs()
    within = date_diff <= pd.Timedelta(days=max_days)
    if not within.any():
        return None
    candidates = df[within]
    min_diff = (candidates["date"] - target_date).abs().min()
    closest = candidates[(candidates["date"] - target_date).abs() == min_diff]
    return float(closest["admissions"].iloc[0])


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Seasonal ratio adjustment for short-lag origins
            seasonal_last_date = last_obs_date - pd.Timedelta(days=364)
            seasonal_target_date = target_end_date - pd.Timedelta(days=364)

            v1 = find_closest_obs(df, seasonal_last_date, max_days=21)
            v2 = find_closest_obs(df, seasonal_target_date, max_days=21)

            if v1 is not None and v1 > 0 and v2 is not None:
                ratio = v2 / v1
                ratio = float(np.clip(ratio, 0.2, 5.0))
                prediction = last_obs_value * ratio
            else:
                # Fallback: persistence
                prediction = last_obs_value
        else:
            # Seasonal naive for long-lag origins (parent logic)
            seasonal_date = target_end_date - pd.Timedelta(days=364)
            date_diff = (df["date"] - seasonal_date).abs()

            within_14 = date_diff <= pd.Timedelta(days=14)
            if within_14.any():
                candidates = df[within_14]
                min_diff = (candidates["date"] - seasonal_date).abs().min()
                closest = candidates[
                    (candidates["date"] - seasonal_date).abs() == min_diff
                ]
                prediction = float(closest["admissions"].iloc[0])
            else:
                within_28 = date_diff <= pd.Timedelta(days=28)
                if within_28.any():
                    candidates = df[within_28]
                    min_diff = (candidates["date"] - seasonal_date).abs().min()
                    closest = candidates[
                        (candidates["date"] - seasonal_date).abs() == min_diff
                    ]
                    prediction = float(closest["admissions"].iloc[0])
                else:
                    # Fallback: mean of observations in same month ± 1 month
                    target_month = target_end_date.month
                    valid_months = set()
                    for dm in [-1, 0, 1]:
                        m = (target_month - 1 + dm) % 12 + 1
                        valid_months.add(m)

                    month_mask = df["date"].dt.month.isin(valid_months)
                    if month_mask.any():
                        prediction = float(df.loc[month_mask, "admissions"].mean())
                    else:
                        # Overall mean
                        prediction = float(df["admissions"].mean())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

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
