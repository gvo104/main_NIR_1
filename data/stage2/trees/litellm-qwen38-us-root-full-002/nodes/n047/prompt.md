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

sample_id: n047. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n022-d001", "hypothesis": "For long-lag origins (161-203 days), the raw 52-week-prior value assumes the current season is at the same level as last year. A ratio of the latest observation to its own 52-week-prior captures the year-over-year level shift and can be applied to the target's 52-week-prior to correct for this. Expected benefit on the 7 long-lag origins where seasonal level differs between years.", "implementation_instructions": "In the long-lag branch (target_lag_days > 21): (1) Find the 52-week-prior of the latest observation date in history. If found and its value > 0, compute ratio = latest_val / prior_of_latest. (2) Find the 52-week-prior of target_end_date (existing logic: exact match, then +/-7 day window, then 4-week median fallback). (3) If ratio is finite and between 0.3 and 3.0, prediction = seasonal_anchor * ratio. (4) Fallback: if the 52-week-prior of the latest observation is not found, is zero, or the ratio is outside [0.3, 3.0], use the raw seasonal_anchor (existing logic unchanged). Required inputs: history.csv, task.json.", "rationale": "In the long_lag fixed input, the latest observation 2024-04-27 has admissions 2337 while its 52-week-prior 2023-04-29 has only 909, implying the current season is ~2.6x stronger. The raw 52-week-prior target (3422) would underpredict if this level shift persists into November.", "title": "Year-over-year ratio adjustment for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2023-04-29", "2024-04-27"], "expected": "Code computes ratio = 2337/909 ≈ 2.57 (within [0.3,3.0]); prediction = 3422 * 2.57 ≈ 8795, which is strictly greater than the raw 52-week-prior value of 3422."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6815.815891392564. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Geometric growth extrapolation for short-lag onset with seasonal fallback.

Mechanism:
- When target_end_date is within ~3 weeks (<=21 days) of the latest released observation:
  a. Check for geometric (multiplicative) growth in the last m=6 values.
  b. If growth detected (at least 3 of last 4 values strictly increasing, at least 3
     valid ratios, geometric mean of last 3 ratios > 1.1), use a damped geometric
     ratio model: effective = 1 + 0.7*(geo_ratio - 1), prediction = latest * effective^(lag/7).
  c. Otherwise, fall back to the parent's damped linear trend.
- When target_lag_days > 21, use the 52-week seasonal anchor (parent logic unchanged).

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deviation: None; implements the planner direction exactly.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])

    # Keep finite rows with date <= issue_date
    df = df[df["date"] <= issue_date].copy()
    df = df[np.isfinite(df["admissions"])].copy()
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        latest_date = df["date"].max()
        latest_val = float(df.loc[df["date"] == latest_date, "admissions"].iloc[0])
        target_lag_days = (target_end_date - latest_date).days

        if target_lag_days <= 21:
            # Short-lag branch
            m = min(6, max(3, len(df)))
            m = min(m, len(df))  # cap by actual available rows
            recent = df.tail(m).reset_index(drop=True)

            if len(recent) < 2:
                prediction = latest_val
            else:
                y = recent["admissions"].values.astype(float)
                use_geometric = False

                # All recent values must be > 0 for ratios to be valid
                if all(v > 0 for v in y):
                    # Compute week-over-week ratios for consecutive pairs
                    ratios = []
                    for i in range(1, len(y)):
                        if y[i - 1] > 0:
                            ratios.append(y[i] / y[i - 1])

                    # Growth detection: need at least 3 valid ratios
                    if len(ratios) >= 3:
                        # Check: at least 3 of the last 4 values are strictly increasing
                        last4 = y[-4:] if len(y) >= 4 else y
                        increases = sum(
                            1 for i in range(1, len(last4)) if last4[i] > last4[i - 1]
                        )

                        # Geometric mean of the last 3 valid ratios
                        last3_ratios = ratios[-3:]
                        geo_mean = float(np.prod(last3_ratios) ** (1.0 / 3.0))

                        if increases >= 3 and geo_mean > 1.1:
                            use_geometric = True

                if use_geometric:
                    # Geometric growth branch
                    last3_ratios = ratios[-3:]
                    geo_ratio = float(np.prod(last3_ratios) ** (1.0 / 3.0))
                    effective = 1.0 + 0.7 * (geo_ratio - 1.0)
                    prediction = latest_val * (effective ** (target_lag_days / 7.0))
                    if not np.isfinite(prediction) or prediction < 0:
                        prediction = latest_val
                else:
                    # Non-growth branch: damped linear trend (parent logic)
                    x = ((recent["date"] - latest_date).dt.days / 7.0).values
                    x_mean = x.mean()
                    y_mean = y.mean()
                    Sxx = ((x - x_mean) ** 2).sum()
                    Sxy = ((x - x_mean) * (y - y_mean)).sum()

                    if Sxx == 0:
                        prediction = latest_val
                    else:
                        slope = Sxy / Sxx
                        prediction = latest_val + 0.5 * slope * (target_lag_days / 7.0)
                        if not np.isfinite(prediction):
                            prediction = latest_val
        else:
            # Seasonal fallback branch (parent logic)
            anchor_date = target_end_date - timedelta(weeks=52)

            exact = df[df["date"] == anchor_date]
            if not exact.empty:
                prediction = float(exact.iloc[0]["admissions"])
            else:
                day_diff = (df["date"] - anchor_date).dt.days.abs()
                candidates = df[day_diff <= 7]
                if not candidates.empty:
                    best_idx = day_diff[candidates.index].idxmin()
                    prediction = float(df.loc[best_idx, "admissions"])
                else:
                    lower = target_end_date - timedelta(weeks=56)
                    upper = target_end_date - timedelta(weeks=48)
                    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
                    if not window.empty:
                        prediction = float(window["admissions"].median())
                    else:
                        prediction = latest_val

    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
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
