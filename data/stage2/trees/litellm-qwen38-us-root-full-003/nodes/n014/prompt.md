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

sample_id: n014. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n006-d000", "hypothesis": "The ratio of last year's target-week value to last year's same-lag-week value captures the seasonal acceleration or deceleration. Multiplying the current observation by this ratio yields a forecast that respects both the current level and the seasonal shape. Expected to outperform Holt's because it avoids fitting a parametric trend over a full seasonal cycle, which confounds trend with seasonality. Should improve MAE on the 28 short-lag origins where Holt's trend is most misleading.", "implementation_instructions": "Read history.csv and task.json. Compute gap_days = (target_end_date - last_obs_date).days. If gap_days <= 28 (short-lag): find obs_a = row closest to (target_end_date - 364 days) in history; find obs_b = row closest to (last_obs_date - 364 days) in history. If obs_b admissions > 0: prediction = last_obs_admissions * (obs_a_admissions / obs_b_admissions). Else fallback to last_obs_admissions. If gap_days > 28 (long-lag): find obs_c = row closest to (target_end_date - 364 days) in history. prediction = obs_c_admissions. If no row within 28 days of the target analogue date, fallback to 0.0. Clip to nonnegative. Write prediction.json.", "rationale": "The persistence baseline (MAE 6332) outperforms Holt's (MAE 10488) because Holt's trend over 83+ weeks spanning a full flu season captures the seasonal decline as a negative trend, leading to under-forecasting in the rising phase. The seasonal ratio directly encodes the week-over-week seasonal change from last year without parametric assumptions.", "title": "Seasonal Ratio Adjustment", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "Short-lag branch (gap=14). Forecast = 2516 * (4387/2776) ≈ 3976. Uses 2023-11-25 as target analogue and 2023-11-11 as last-obs analogue."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 10488.507885815605. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Holt's Double Exponential Smoothing for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (gap_days <= 28): Apply Holt's method (alpha=0.3, beta=0.1)
  over the full history. Forecast = level_{n-1} + h * trend_{n-1} where
  h = round(gap_days / 7).
- Long-lag regime (gap_days > 28): Annual analogue (observation closest to
  target_end_date - 364 days, preserving day-of-week alignment).
- Fallback: n==0 -> 0, n==1 -> y_0, n==2 -> y_1 (last observation).

Applicability: Holt's method adaptively weights recent observations more heavily
than older ones via recursive exponential smoothing, producing a smoother and
more conservative trend estimate than fixed-window OLS. This avoids
over-extrapolation from transient slopes that a straight line fitted over 8
weeks might capture.

Deviation from parent: Replaces the 8-week OLS linear trend with Holt's
recursive exponential smoothing. The long-lag annual-analogue branch is
preserved unchanged from the parent.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = float(history["admissions"].iloc[0])
    elif n == 2:
        prediction = float(history["admissions"].iloc[1])
    else:
        last_obs_date = history["date"].iloc[-1]
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 28:
            # Long-lag: annual analogue fallback
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs = (history["date"] - target_last_year).abs()
            idx = diffs.idxmin()
            prediction = float(history["admissions"].iloc[idx])
        else:
            # Short-lag: Holt's double exponential smoothing
            alpha = 0.3
            beta = 0.1

            y = history["admissions"].values.astype(float)

            # Initialize level and trend
            level = y[0]
            trend = y[1] - y[0]

            # Recursive update for t = 1, 2, ..., n-1
            for t in range(1, n):
                prev_level = level
                level = alpha * y[t] + (1.0 - alpha) * (prev_level + trend)
                trend = beta * (level - prev_level) + (1.0 - beta) * trend

            # Forecast horizon in weeks
            h = round(gap_days / 7.0)
            h = max(0, h)

            prediction = level + h * trend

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
