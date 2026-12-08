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

sample_id: n024. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n011-d000", "hypothesis": "For the 28 origins with target_lag_days <= 14, the latest observation and the 14-day year-over-year change at the same calendar dates are more informative than persistence alone. Scaling the last observation by (target analogue / last-observed analogue) uses the available seasonal slope and is expected to reduce MAE when influenza is ascending or descending over the two-week gap.", "implementation_instructions": "Modify only the target_lag_days <= 14 branch of the parent. Read task.json and history.csv; parse dates; sort by date; keep rows with date <= issue_date. If 0 rows output 0.0; if 1 row output that value. Let last be the final row, base=last.admissions, lag=(target_end_date-last.date).days. For lag <= 14, find the nearest row to target_end_date - 364 days (A) and to last.date - 364 days (B), accepting a match within 7 days. If both exist: if B > 0, r = A / B clipped to [0.5, 2.0] and pred = base * r; otherwise pred = A if A > 0 else base. If only A exists, pred = A if A > 0 else base. If no analogue exists, pred = base. Keep the long-lag branch unchanged, ensure finite nonnegative, and write prediction.json.", "rationale": "In short_lag, 2024-11-09=2516, while the same two-week window last year is 2023-11-11=2776 to 2023-11-25=4387, a large seasonal change that the parent's persistence branch discards.", "title": "Short-lag seasonal-bridge ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "lag=14, so it takes the short-lag seasonal-bridge branch and outputs 2516 * (4387 / 2776) approximately 3976.1, not the persistence value 2516."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6235.571428571428. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Seasonal-ratio adjusted annual analogue for long-lag forecasting.

Mechanism:
- Short-lag regime (target_lag_days <= 14): Use persistence (last observed value).
  Rationale: When the target is within 2 weeks of the last observation, the
  seasonal state has not shifted significantly, making the most recent value
  a stronger predictor.
- Long-lag regime (target_lag_days > 14):
  1. Find the target's annual analogue: row closest to target_end_date - 364 days -> A.
  2. For each of the last 4 observations, find its own annual analogue (row closest
     to obs_date - 364 days). Compute ratio_i = obs_value / analogue_value.
     Skip any ratio where the analogue value is zero (division by zero guard).
  3. Compute the median ratio R from the available ratios.
  4. If at least 2 valid ratios exist and 0.5 <= R <= 2.0: forecast = A * R.
     Otherwise: forecast = A (raw annual analogue).
- If fewer than 55 total rows in long-lag: fall back to median of all observations.
- Zero rows: 0.0. One row: that value.

This adjusts the raw annual analogue by a year-over-year intensity ratio computed
from recent observations relative to their own annual analogues, capturing whether
the current season is running above or below last year's level.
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

    if n_rows == 0:
        prediction = 0.0
    elif n_rows == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_observed_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_observed_date).days

        if target_lag_days <= 14:
            # Short-lag: persistence
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: seasonal-ratio adjusted annual analogue
            if n_rows >= 55:
                # Step 1: Find target's annual analogue
                target_analogue_date = target_end_date - pd.Timedelta(days=364)
                date_diffs_target = (df["date"] - target_analogue_date).abs()
                target_analogue_idx = date_diffs_target.idxmin()
                A = float(df.loc[target_analogue_idx, "admissions"])

                # Step 2: For last 4 observations, find their annual analogues
                last_4 = df.iloc[-4:]
                ratios = []
                for _, row in last_4.iterrows():
                    obs_date = row["date"]
                    obs_value = float(row["admissions"])
                    analogue_date = obs_date - pd.Timedelta(days=364)
                    date_diffs = (df["date"] - analogue_date).abs()
                    analogue_idx = date_diffs.idxmin()
                    analogue_value = float(df.loc[analogue_idx, "admissions"])
                    if analogue_value > 0:
                        ratios.append(obs_value / analogue_value)

                # Step 3 & 4: Compute median ratio and decide
                if len(ratios) >= 2:
                    R = float(np.median(ratios))
                    if 0.5 <= R <= 2.0:
                        prediction = A * R
                    else:
                        prediction = A
                else:
                    prediction = A
            else:
                prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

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
