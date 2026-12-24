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

sample_id: n078. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n038-d000", "hypothesis": "Replacing single-point prior-year values with 3-week averages in the seasonal ratio reduces week-to-week noise, producing more stable short-lag predictions. Since 28 of 35 origins are short-lag, even small per-origin MAE reductions compound to meaningful overall improvement.", "implementation_instructions": "In the short-lag branch (n>=2, w<=4), modify the seasonal ratio computation as follows: (1) For ta: instead of taking the single closest row to target_end_date - 364d, find that index then average the admissions values at indices [idx-1, idx, idx+1] (clipped to valid range). (2) For cp: instead of taking the single closest row to last_obs_date - 364d, find that index then average the admissions values at indices [idx-1, idx, idx+1] (clipped to valid range). (3) Keep the same 7-day proximity check (use the center point's distance). (4) Keep ratio clipping at [0.25, 4.0] and the 0.5/0.5 blend weight unchanged. (5) Fallback: if fewer than 2 valid indices exist for either average, use the single point as before. All other branches (damped trend, long-lag, n=1, n=0) remain identical.", "rationale": "The parent's seasonal ratio uses exactly one row for ta_value (closest to target_end_date - 364d) and one row for cp_value (closest to last_obs_date - 364d). Influenza admissions have high week-to-week variability during seasonal transitions, so a single point can deviate substantially from the local seasonal level, introducing noise into the ratio and the final blend.", "title": "Multi-week smoothed seasonal ratio for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "Enters short-lag ensemble branch (w=2.0<=4); prediction > 2516 (last observed value) because both damped trend (rising 287→2516) and smoothed seasonal (prior-year ~4387 scaled by ratio <1) exceed the last observation."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 4813.448597958339. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Short-lag damped-trend/seasonal-ratio ensemble for weekly US influenza hospital admissions.

Mechanism:
- Compute w = (target_end_date - last_obs_date).days / 7.0.
- If n >= 2 and w <= 4:
  1. Damped trend: OLS slope on last min(6, n) observations, phi=0.5,
     damped_sum = phi*(1-phi**w)/(1-phi), trend = max(0, last_value + slope*damped_sum).
  2. Seasonal ratio: ta = target_end_date - 364 days, cp = last_date - 364 days.
     Find closest rows to ta and cp. If both exist within 7 days and prior_value > 0,
     ratio = last_value/prior_value clipped to [0.25, 4],
     seasonal = max(0, target_value * ratio).
     prediction = 0.5*trend + 0.5*seasonal.
  3. If seasonal conditions not met, prediction = trend.
- If n >= 2 and w > 4: multi-week annual analogue (closest row to target_end_date - 364
  days plus one adjacent before and after, unweighted mean).
- If n == 1: use that single value.
- If n == 0: prediction = 0.0.

Deviation from parent: The parent's short-lag branch uses only the damped trend.
This implementation adds a 50/50 ensemble with a previous-year seasonal target scaled
by the current/previous-year ratio when prior-year dates are available and the ratio
is not extreme, which should improve accuracy when seasonal patterns are present.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_obs_date = df["date"].iloc[-1]

    w = (target_end_date - last_obs_date).days / 7.0

    if n >= 2 and w <= 4:
        # Damped trend on last min(6, n) observations
        m = min(6, n)
        y = df["admissions"].iloc[-m:].values.astype(float)
        x = np.arange(m, dtype=float)

        x_mean = x.mean()
        y_mean = y.mean()
        ss_xx = np.sum((x - x_mean) ** 2)
        ss_xy = np.sum((x - x_mean) * (y - y_mean))

        b = ss_xy / ss_xx

        phi = 0.5
        damped_sum = phi * (1.0 - phi**w) / (1.0 - phi)

        last_value = float(y[-1])
        trend = max(0.0, last_value + b * damped_sum)

        # Seasonal ratio component
        ta = target_end_date - pd.Timedelta(days=364)
        cp = last_obs_date - pd.Timedelta(days=364)

        # Find closest row to ta (target's prior-year date)
        idx_ta = (df["date"] - ta).abs().idxmin()
        ta_date = df["date"].iloc[idx_ta]
        ta_value = float(df["admissions"].iloc[idx_ta])

        # Find closest row to cp (last obs's prior-year date)
        idx_cp = (df["date"] - cp).abs().idxmin()
        cp_date = df["date"].iloc[idx_cp]
        cp_value = float(df["admissions"].iloc[idx_cp])

        # Check both are within 7 days of their target dates
        ta_diff = abs((ta_date - ta).days)
        cp_diff = abs((cp_date - cp).days)

        if ta_diff <= 7 and cp_diff <= 7 and cp_value > 0:
            ratio = last_value / cp_value
            ratio = max(0.25, min(4.0, ratio))
            seasonal = max(0.0, ta_value * ratio)
            prediction = 0.5 * trend + 0.5 * seasonal
        else:
            prediction = trend

    elif n >= 2 and w > 4:
        # Multi-week annual analogue: closest row to target_end_date - 364 days
        # plus one adjacent before and after
        analogue_date = target_end_date - pd.Timedelta(days=364)
        idx = (df["date"] - analogue_date).abs().idxmin()

        lo = max(0, idx - 1)
        hi = min(n - 1, idx + 1)
        window = df["admissions"].iloc[lo : hi + 1].values.astype(float)
        prediction = float(np.mean(window))
        prediction = max(0.0, prediction)

    elif n == 1:
        prediction = float(df["admissions"].iloc[0])

    else:
        prediction = 0.0

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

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
