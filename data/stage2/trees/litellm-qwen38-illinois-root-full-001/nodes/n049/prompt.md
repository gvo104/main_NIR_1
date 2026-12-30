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

sample_id: n049. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n023-d001", "hypothesis": "During the rising phase of flu season, week-over-week changes accelerate, so the most recent changes are more representative of the current trend than older ones. An exponentially weighted average of the last 4 changes (halving weight per step back) gives more emphasis to recent acceleration while retaining robustness to a single outlier. Expected to produce a slightly higher forecast than the median during escalation, reducing under-forecasting bias on the 28 short-lag origins.", "implementation_instructions": "Read task.json and history.csv as in the parent. Compute lag_days = (target_end_date - last_observed_date).days. If lag_days <= 28 (short-lag branch): (1) Take the last N = min(5, len(df)) observations. (2) If N < 2, fall back to persistence (last value). (3) Compute successive differences: changes = np.diff(y) giving N-1 values. (4) Compute exponentially weighted average: assign weight 0.5^i to the i-th change from the most recent (i=0 for newest). ewma_change = sum(w_i * change_i) / sum(w_i). (5) forecast = last_value + ewma_change. (6) Clamp to max(0, forecast). If lag_days > 28: use the parent's long-lag annual analogue logic unchanged. If history is empty: forecast = 0.0. This differs from the parent only in step 4 (EWMA instead of median); all other logic is identical.", "rationale": "In the short_lag case, the 4 successive changes are [4, 7, 15, 7] (oldest to newest). The median is 7, but the most recent two changes (15, 7) average to 11, reflecting the steeper recent rise. The EWMA with halving weights gives (1*7 + 0.5*15 + 0.25*7 + 0.125*4)/1.875 ≈ 8.9, between the median (7) and the recent-2 mean (11). This captures the acceleration without the outlier sensitivity that made the linear trend (n010, MAE 278.9) worse than persistence.", "title": "Exponentially weighted momentum (short-lag refinement)", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "Short-lag branch taken (lag_days=14). Changes from last 5 obs [1,5,12,27,34] are [4,7,15,7]. EWMA with halving weights ≈ 8.9, so forecast ≈ 34 + 8.9 = 42.9, which exceeds the parent's median-based forecast of 41, confirming the EWMA captures more of the recent acceleration."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 229.1. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Median-change momentum for short-lag forecasting of weekly Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short-lag branch): Take the last min(5, len) observations.
  Compute successive differences (up to 4 weekly changes). Take the median of these changes.
  Set forecast = last_value + median_change. The median is less affected by a single
  anomalous week than the mean or a fitted slope, making it more robust than the linear
  trend used in the parent while remaining more responsive than pure persistence.
  - Fallback to persistence if fewer than 2 observations.
- If lag_days > 28 (long-lag branch): Use the annual analogue (target_end_date - 364 days)
  with the same fallback chain as the parent.

Clamp to max(0, forecast). Fallback: if history is empty, forecast = 0.0.

Deviation from plan: None. The implementation follows the direction exactly.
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
            # Short-lag branch: median-change momentum
            N = min(5, len(df))
            if N < 2:
                # Fallback to persistence
                forecast = float(df["admissions"].iloc[-1])
            else:
                recent = df.iloc[-N:]
                y = recent["admissions"].values.astype(float)
                # Successive differences (N-1 changes)
                changes = np.diff(y)
                median_change = float(np.median(changes))
                last_value = float(y[-1])
                forecast = last_value + median_change
                forecast = max(0.0, forecast)
        else:
            # Long-lag branch: annual analogue logic (unchanged from parent)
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
