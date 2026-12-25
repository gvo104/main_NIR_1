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

sample_id: n031. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n014-d001", "hypothesis": "The parent long-lag branch uses only last year's target-week analogue and ignores the level change between the latest available season and the prior season. A small damped year-over-year scale from the last observation to its one-year-ago counterpart should improve the 7 long-lag origins when seasonal level is trending, while clamping prevents overreaction to one noisy week.", "implementation_instructions": "Keep the parent short-lag branch. For gap_days > 28, find base_analogue as the history row closest to target_end_date - 364 days; if no row is within 28 days, prediction=0.0 as in the parent. Otherwise base=that value. For the scale, current=last_obs_admissions and prior=the closest row to last_obs_date - 364 days, valid only if within 28 days. If prior is not valid, prior_admissions == 0, or current/prior is nonfinite, set scale=1.0. Otherwise raw=current/prior, scale=1 + 0.25*(raw - 1), and clamp scale to [0.80, 1.25]. prediction=base*scale. Preserve empty-history and one-row fallbacks and force finite nonnegative output.", "rationale": "In long_lag, latest row 2024-04-27 is 2337 while the one-year-ago row 2023-04-29 is 909, a large visible YoY season-tail increase, whereas the parent would output the raw target analogue 2023-11-18=3422.", "title": "Long-lag damped year-over-year season scale", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2023-04-29"], "expected": "gap_days=203 selects the long-lag branch; base 2023-11-18=3422, current/prior=2337/909, damped scale clamps to 1.25, so prediction=3422*1.25=4277.5."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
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
