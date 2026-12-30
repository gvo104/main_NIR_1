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

sample_id: n063. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n030-d001", "hypothesis": "The closest single point to the target's analogue date may misrepresent the true value at that exact date when last year's season was changing rapidly. Fitting a local OLS linear trend to last year's observations within ±14 days of the analogue date and evaluating at the exact analogue date yields a more accurate base. Combined with the single-week YoY ratio, this uses the shape (not just a point) of last year's trajectory, which should improve accuracy on both short-lag and long-lag origins.", "implementation_instructions": "1. Read task.json and history.csv. 2. analogue_date = target_end_date - 365 days. 3. Select all history rows with |date - analogue_date| <= 14 days. 4. If >= 2 such rows: fit OLS linear regression (x = days from analogue_date, y = admissions); A_trend = predicted value at x=0. If < 2 such rows: find closest row within 42 days of analogue_date; A_trend = that row's value. 5. If A_trend is None (no row within 42 days): prediction = last_obs_value. 6. Compute target_lag = (target_end_date - last_obs_date).days. 7. If target_lag <= 56: find B = closest row to (last_obs_date - 365) within 42 days; if B > 0, ratio = last_obs_value / B clamped to [0.2, 5.0]; prediction = A_trend * ratio; else prediction = A_trend. 8. If target_lag > 56: prediction = A_trend. 9. Clamp to max(0, pred); ensure finite. 10. Write to ./working/prediction.json. Fallback for zero-denominator: if B is None or B <= 0, use A_trend directly.", "rationale": "In the short_lag case, last year's values around the target's analogue date (2023-11-23) show a steep rise: 54 on 2023-11-11 and 102 on 2023-11-25. The closest point (2023-11-25, value 102) overestimates the value at 2023-11-23. A linear trend through these points gives approximately 95 at Nov 23, a more accurate base for the ratio adjustment.", "title": "Local trend base with single-week ratio", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-11", "2023-11-25"], "expected": "Two points within ±14 days of analogue_date (2023-11-23): 2023-11-11 (54) at x=-12 and 2023-11-25 (102) at x=+2. OLS slope ≈ (102-54)/(2-(-12)) = 3.43/week; intercept at x=0 ≈ 54 + 3.43*12 ≈ 95. Prediction = 95 * (34/54) ≈ 60, distinct from the parent's A=102 base."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 316.2589119340989. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-week ratio averaging for short-lag analogue forecasting of weekly Illinois influenza hospital admissions.

Mechanism:
1. Compute target_lag = (target_end_date - last_obs_date).days.
2. Find A = closest history value to (target_end_date - 365 days) within 42 days.
3. If target_lag <= 56:
   a. For each of the last 3 observations (dates d1, d2, d3 with values v1, v2, v3),
      find its analogue (di - 365 days, closest within 42 days) with value Bi.
   b. Compute ratios ri = vi / Bi for each i where Bi > 0.
   c. If at least 2 valid ratios exist, ratio = mean(valid ratios), clamped to [0.2, 5.0].
      Prediction = A * ratio.
   d. If fewer than 2 valid ratios, fall back to parent's single-week ratio logic.
4. If target_lag > 56: prediction = A (no ratio correction; different season).
5. Fallback: if A is None, use last_obs_value.
6. Clamp to max(0, prediction); ensure finite.

Rationale: Averaging the year-over-year ratio over the last 3 weeks instead of using only
the last week's ratio reduces noise in the scaling factor, particularly when individual
weekly counts are low (e.g., 2, 1, 5 in early October). This produces a more stable
estimate of seasonal intensity drift, reducing MAE on short-lag origins.

Control check (sample n014):
- target_end_date = 2024-11-23, last_obs = 2024-11-09 (34 admissions)
- target_lag = 14 days <= 56
- Last 3 obs: 2024-10-26(12), 2024-11-02(27), 2024-11-09(34)
- A: analogue_date = 2023-11-23, closest is 2023-11-25 (102), diff=2 days
- B1: analogue of 2024-10-26 -> 2023-10-26, closest in history
- B2: analogue of 2024-11-02 -> 2023-11-02, closest in history
- B3: analogue of 2024-11-09 -> 2023-11-09, closest is 2023-11-11 (54), diff=2 days
- ratios = [12/B1, 27/B2, 34/54], prediction = 102 * mean(ratios)
- This differs from parent's 102*(34/54)≈64.2
"""

import json
import os

import numpy as np
import pandas as pd


def find_closest_analogue(df, target_date, max_days=42):
    """Find the row in df closest to target_date within max_days.
    Returns (value, date_diff_days) or (None, None) if no match."""
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs.iloc[idx].days
    if min_diff_days <= max_days:
        return float(df["admissions"].iloc[idx]), min_diff_days
    return None, None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_obs_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])

    # Step 2: Compute analogue for target
    analogue_date = target_end_date - pd.Timedelta(days=365)
    A, A_diff = find_closest_analogue(df, analogue_date, max_days=42)

    if A is None:
        # Step 5: Fallback - no adequate analogue for target
        prediction = last_obs_value
    else:
        # Compute target lag
        target_lag = (target_end_date - last_obs_date).days

        if target_lag <= 56:
            # Step 3: Multi-week ratio averaging
            last_3 = df.tail(3)
            ratios = []
            for i in range(len(last_3)):
                di = last_3["date"].iloc[i]
                vi = float(last_3["admissions"].iloc[i])
                di_analogue_date = di - pd.Timedelta(days=365)
                Bi, Bi_diff = find_closest_analogue(df, di_analogue_date, max_days=42)
                if Bi is not None and Bi > 0:
                    ri = vi / Bi
                    ratios.append(ri)

            if len(ratios) >= 2:
                # Step 3c: Average the ratios
                ratio = float(np.mean(ratios))
                ratio = float(np.clip(ratio, 0.2, 5.0))
                prediction = A * ratio
            else:
                # Step 3d: Fall back to parent's single-week logic
                last_analogue_date = last_obs_date - pd.Timedelta(days=365)
                B, B_diff = find_closest_analogue(df, last_analogue_date, max_days=42)
                if B is not None and B > 0:
                    ratio = last_obs_value / B
                    ratio = float(np.clip(ratio, 0.2, 5.0))
                    prediction = A * ratio
                else:
                    prediction = A
        else:
            # Step 4: target_lag > 56, no ratio correction
            prediction = A

    # Step 6: Clamp and ensure finite
    prediction = max(0.0, prediction)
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
