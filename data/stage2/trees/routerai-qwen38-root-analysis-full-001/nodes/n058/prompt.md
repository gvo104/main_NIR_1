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

sample_id: n058. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n028-d000", "hypothesis": "For target_lag_days <= 14, the prior-year change from the week matching the last observation to the target week captures seasonal acceleration or decay that a local 6-week linear fit can miss, especially when recent slope is flat or negative. Adding that seasonal delta to the last value should lower MAE on the 28 short-lag origins and reduce repeated last-value predictions when the prior-year delta is nonzero.", "implementation_instructions": "Read task.json and history.csv; sort history by date. Let last_date, last_val, target_end, and target_lag_days = (target_end - last_date).days. If target_lag_days <= 14: compute d_t = target_end - 364 days and d_l = last_date - 364 days. Find the nearest history rows to d_t and d_l. If both are within 7 days and finite, set seasonal_delta = val_t - val_l and prediction = max(0, last_val + seasonal_delta). If either prior-year date is missing or farther than 7 days, fall back to the parent short-lag branch: linear trend on the last min(6, n_rows) rows, using the last value if the fitted slope is negative or if n_rows < 4. If history is empty, write 0.0. Use no learned training; all operations are deterministic nearest-date lookups and final clipping to a finite nonnegative number.", "rationale": "In the fixed short_lag case, the parent short-lag branch uses only the last six weeks, but the released prior-year rows show 2023-11-11=2776 and 2023-11-25=4387, a +1611 seasonal ramp available at forecast time while last is 2024-11-09=2516.", "title": "Short-lag seasonal momentum adjustment", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "target_lag=14, prior-year delta=4387-2776=1611, so the seasonal branch predicts max(0, 2516+1611)=4127."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6353.980952380951. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Unscaled annual analogue for long-lag origins.

Mechanism:
- For short-lag origins (target_lag_days <= 14 and n_rows >= 4): Use linear trend
  extrapolation from the last 6 observations.
- For long-lag origins (target_lag_days > 14) with sufficient history (n_rows >= 55):
  1. Find the annual analogue A (closest observation to target_end_date - 364 days).
  2. If the closest observation is within 7 days of target_end_date - 364 days,
     set prediction = A.
  3. Otherwise, fall back to the overall median of admissions.
- Fallbacks: n_rows < 4 -> last value; 4 <= n_rows < 55 with long lag -> median.

Deviation from parent: The season-intensity ratio scaling (computing ratios from
the last 12 observations matched to their 364-day-prior counterparts) has been
removed entirely. The unscaled annual analogue is used directly. This is based on
empirical evidence that the ratio scaling introduces more error than it corrects
for inter-seasonal intensity variation (parent MAE 7125.92 vs unscaled 6353.98).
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

    n_rows = len(df)
    last_date = df["date"].iloc[-1]
    target_lag_days = (target_end_date - last_date).days

    if target_lag_days <= 14 and n_rows >= 4:
        # Short-lag: linear trend extrapolation
        n_window = min(6, n_rows)
        window = df.tail(n_window)
        y = window["admissions"].values.astype(float)
        x = np.arange(n_window, dtype=float)

        coeffs = np.polyfit(x, y, 1)
        b = coeffs[0]
        a = coeffs[1]

        if b < 0:
            prediction = float(y[-1])
        else:
            x_target = (n_window - 1) + round(target_lag_days / 7)
            prediction = a + b * x_target
            if prediction < 0:
                prediction = 0.0
    elif n_rows < 4:
        # Fallback: too few rows for any meaningful forecast
        prediction = float(df["admissions"].iloc[-1])
    elif n_rows < 55:
        # Long-lag but insufficient history for annual analogue
        prediction = float(df["admissions"].median())
    else:
        # Long-lag with sufficient history: unscaled annual analogue
        target_minus_52 = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - target_minus_52).abs()
        idx_a = date_diffs.idxmin()
        min_diff = date_diffs.min()

        if min_diff <= pd.Timedelta(days=7):
            prediction = float(df.loc[idx_a, "admissions"])
        else:
            prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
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
