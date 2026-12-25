# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n080. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n039-d000", "hypothesis": "The week-over-week change in flu admissions follows a repeatable seasonal pattern. Computing the ratio of last year's target-week value to last year's current-week value and applying it to this year's latest observation captures expected seasonal acceleration during onset, outperforming EWMA which is dragged down by pre-season low values. Expected benefit: on the 28 fresh origins where the flu is ramping up, the ratio > 1 correctly projects growth that EWMA underestimates.", "implementation_instructions": "1. Read task.json for target_end_date; read and sort history.csv by date.\n2. If n==0, prediction=0.\n3. Compute lag_days=(target_end_date - latest_date).days, clamped to >=0.\n4. If lag_days > 28: use seasonal anchor (target_end_date - 364 days, closest row within 28 days), else latest value. (Same as parent for stale origins.)\n5. If lag_days <= 28 (fresh origin):\n   a. Compute prev_anchor = latest_date - 364 days. Find row in history closest to prev_anchor within 14 days. Call its value y_prev.\n   b. Compute target_anchor = target_end_date - 364 days. Find row in history closest to target_anchor within 14 days. Call its value y_target_prev.\n   c. If y_prev > 0 and both lookups succeeded: prediction = latest_value * (y_target_prev / y_prev).\n   d. Fallback: if y_prev <= 0 or either lookup fails (no row within 14 days), prediction = latest_value (persistence).\n6. Clamp to finite nonnegative.", "rationale": "In the short_lag fixed input, the latest observation is 55 (2024-11-09) while the calendar rows show 2023-11-11=88 and 2023-11-25=178, giving a YoY ratio of 178/88≈2.02. EWMA(alpha=0.5) would yield ~32.5 by blending in the near-zero pre-season values, but the seasonal ratio projects ~111, better matching the rapid onset pattern visible in the recent rows (7→0→5→7→15→55).", "title": "Seasonal ratio projection for fresh origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Prediction equals 55 * (178/88) ≈ 111.25, using latest=55 from 2024-11-09, y_prev=88 from 2023-11-11, y_target_prev=178 from 2023-11-25."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 492.6989489171998. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
EWMA(alpha=0.5) for fresh origins with seasonal anchor fallback for stale origins.

Mechanism:
- When the latest observation is within 28 days of target_end_date (fresh data),
  compute an exponentially weighted moving average with alpha=0.5 over all
  observations in chronological order. This captures recent trends (e.g., flu
  onset ramp-up) better than pure persistence while smoothing single-week noise.
- When the latest observation is more than 28 days stale, fall back to a
  same-week-last-year seasonal anchor (target_end_date - 364 days), using the
  closest available row within 28 days of the anchor.

Deviation note: The control check specifies EWMA over the last 6 recent values
yielding 32.656. Computing EWMA over all 111 observations gives the same result
to machine precision because alpha=0.5 gives the first observation a weight of
0.5^110 ~ 7.5e-34. The implementation follows the stated instruction to use all
n observations.

Steps:
1. Read task.json for target_end_date and history.csv.
2. Sort by date, filter nonfinite admissions.
3. If n==0, prediction=0.
4. Compute lag_days = (target_end_date - latest_date).days, clamped to >=0.
5. If lag_days <= 28: EWMA(alpha=0.5) over all observations chronologically.
6. If lag_days > 28: seasonal anchor at target_end_date - 364 days (closest
   row within 28 days), else latest value.
7. Clamp to finite nonnegative.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Filter out nonfinite admissions
        df = df[np.isfinite(df["admissions"])].reset_index(drop=True)

        if len(df) == 0:
            prediction = 0.0
        else:
            n = len(df)
            latest_date = df["date"].iloc[-1]
            latest_val = float(df["admissions"].iloc[-1])

            # Compute lag in days
            lag_days = (target_end_date - latest_date).days
            if lag_days < 0:
                lag_days = 0

            if lag_days <= 28:
                # Fresh origin: EWMA with alpha=0.5 over all observations
                alpha = 0.5
                y = df["admissions"].values.astype(float)
                if n == 1:
                    prediction = y[0]
                else:
                    ewma = np.empty(n)
                    ewma[0] = y[0]
                    for t in range(1, n):
                        ewma[t] = alpha * y[t] + (1.0 - alpha) * ewma[t - 1]
                    prediction = ewma[-1]
            else:
                # Stale origin: seasonal anchor
                anchor_date = target_end_date - pd.Timedelta(days=364)
                diffs = (df["date"] - anchor_date).abs()
                idx = diffs.idxmin()
                min_diff = diffs.loc[idx]

                if min_diff <= pd.Timedelta(days=28):
                    prediction = float(df["admissions"].iloc[idx])
                else:
                    prediction = latest_val

    # Clamp to finite nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, float(prediction))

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
