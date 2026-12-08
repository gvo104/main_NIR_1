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

sample_id: n025. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n011-d001", "hypothesis": "For the seven origins with target_lag_days > 14, the parent scales the target's annual analogue with ratios from only the last four observations, which in long_lag are late-spring values. A median year-over-year ratio over the season beginning at the target's annual analogue uses all released same-season observations and is expected to reduce MAE by capturing full-season intensity rather than a short terminal tail.", "implementation_instructions": "Replace only the long-lag branch. Read task.json and history.csv; parse dates; sort; keep rows with date <= issue_date. Keep 0/1 row fallbacks. For lag > 14 and n_rows >= 55: find the nearest row to target_end_date - 364 days; let A_date and A be its date and value. If A is found, season_rows = rows with A_date <= date <= min(last_date, A_date + 210 days). For each season row y, find the nearest row x to y.date - 364 days within 7 days; if x.admissions > 0, append y.admissions / x.admissions. If at least 3 ratios exist, R = median(ratios), clip R to [0.5, 2.0], and pred = A * R. If fewer than 3 ratios exist or A is missing, pred = A if A exists and A > 0, else median of the last 52 values if available, else median of all values. For n_rows < 55, use A if found and >0, else median of all values. Skip zero denominators. Ensure finite nonnegative and write prediction.json. Do not change the short-lag branch.", "rationale": "long_lag has 83 rows ending 2024-04-27, includes target analogue 2023-11-18=3422, and includes 2024-03-23=5911 outside the parent's last-4 window, so a full-season ratio pool is available.", "title": "Long-lag full-season intensity ratio", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2023-04-29"], "expected": "lag=203>14, so it uses the long-lag full-season branch with A=2023-11-18 (3422); the season window starts at 2023-11-18 rather than only the last four rows and includes 2024-04-27=2337 vs 2023-04-29=909, so output is 3422*clip(median_ratio,0.5,2.0) or 3422 if fewer than 3 valid ratios."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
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
