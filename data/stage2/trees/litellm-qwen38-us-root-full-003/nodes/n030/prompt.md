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

sample_id: n030. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n014-d000", "hypothesis": "The parent short-lag forecast uses only the last observed week and a single last-year ratio, which can be noisy when the current anchor or denominator is an outlier. Blending 50/50 with last year's target-week value should reduce single-week ratio variance while preserving the parent's seasonal adjustment, improving the 28 14-day-lag origins especially when the current week is unusually high or low relative to last year.", "implementation_instructions": "Keep the parent regime split and edge cases. For gap_days <= 28, compute last_obs_date and last_obs_admissions from the final history row. Let obs_a be the closest row to target_end_date - 364 days and obs_b the closest row to last_obs_date - 364 days; consider a row valid only if it is within 28 days. If obs_a and obs_b are valid and obs_b_admissions > 0, ratio_pred = last_obs_admissions * obs_a_admissions / obs_b_admissions; otherwise ratio_pred = last_obs_admissions. If obs_a is valid and obs_a_admissions > 0, prediction = 0.5 * ratio_pred + 0.5 * obs_a_admissions; otherwise prediction = ratio_pred. If history is empty output 0.0; if one row output that row. Force finite nonnegative output and use only history.csv rows.", "rationale": "In short_lag, last_obs 2024-11-09 is 2516, the nearest last-year base 2023-11-11 is 2776, and the nearest last-year target 2023-11-25 is 4387, so the parent ratio gives about 3976, below the target analogue 4387; blending uses both the ratio adjustment and the absolute seasonal level.", "title": "Short-lag blend of seasonal ratio and target analogue", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "gap_days=14 selects the short-lag blend; with values 2516, 4387, and 2776 it outputs (2516*4387/2776 + 4387)/2, finite and between 3976 and 4387, about 4181.6."}}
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
#!/usr/bin/env python3
"""
Seasonal Ratio Adjustment for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (gap_days <= 28): Compute the ratio of last year's
  target-week value to last year's same-lag-week value. Specifically:
    obs_a = observation closest to (target_end_date - 364 days)
    obs_b = observation closest to (last_obs_date - 364 days)
    prediction = last_obs_admissions * (obs_a_admissions / obs_b_admissions)
  If obs_b_admissions == 0, fallback to last_obs_admissions.
- Long-lag regime (gap_days > 28): Use the annual analogue directly.
    obs_c = observation closest to (target_end_date - 364 days)
    prediction = obs_c_admissions
  If no row within 28 days of the target analogue date, fallback to 0.0.

Applicability: The seasonal ratio directly encodes the week-over-week seasonal
change from last year without parametric trend assumptions. This avoids the
confounding of trend and seasonality that plagues Holt's method over a full
seasonal cycle, where the seasonal decline is misinterpreted as a negative
trend, leading to under-forecasting in the rising phase.

Deviation from parent: Replaces Holt's double exponential smoothing with the
seasonal ratio approach for the short-lag branch. The long-lag annual-analogue
branch is preserved from the parent.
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
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs_admissions = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 28:
            # Long-lag: annual analogue
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs = (history["date"] - target_last_year).abs()
            idx = diffs.idxmin()
            min_diff = diffs.iloc[idx]

            if min_diff <= pd.Timedelta(days=28):
                prediction = float(history["admissions"].iloc[idx])
            else:
                prediction = 0.0
        else:
            # Short-lag: seasonal ratio adjustment
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            last_obs_analogue_date = last_obs_date - pd.Timedelta(days=364)

            # Find obs_a: closest to target_analogue_date
            diffs_a = (history["date"] - target_analogue_date).abs()
            idx_a = diffs_a.idxmin()
            obs_a_admissions = float(history["admissions"].iloc[idx_a])

            # Find obs_b: closest to last_obs_analogue_date
            diffs_b = (history["date"] - last_obs_analogue_date).abs()
            idx_b = diffs_b.idxmin()
            obs_b_admissions = float(history["admissions"].iloc[idx_b])

            if obs_b_admissions > 0:
                prediction = last_obs_admissions * (obs_a_admissions / obs_b_admissions)
            else:
                prediction = last_obs_admissions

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
