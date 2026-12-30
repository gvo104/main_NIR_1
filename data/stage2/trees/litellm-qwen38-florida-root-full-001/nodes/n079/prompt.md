# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n079. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n038-d001", "hypothesis": "For long-lag origins, scaling the seasonal analogue by the ratio of the most recent season's peak to the previous season's peak accounts for year-over-year intensity shifts. Expected effect: better calibration on the 7 long-lag origins where the seasonal analogue may come from a different-intensity year.", "implementation_instructions": "1. Read history.csv and task.json as in parent. 2. Compute lag_days. If lag_days<=28: use parent logic unchanged. 3. If lag_days>28 (long-lag): a) Define Season 2 window: dates in [target_end_date - 546 days, target_end_date - 182 days] (the ~26-week season ending 26 weeks before target). b) Define Season 1 window: dates in [target_end_date - 910 days, target_end_date - 546 days] (the ~26-week season before that). c) peak2 = max admissions in Season 2 rows; peak1 = max admissions in Season 1 rows. d) If both seasons have >=4 rows and peak1>0: ratio = clip(peak2/peak1, 0.5, 2.0). Else: ratio=1.0 (fallback to parent). e) seasonal_target = target_end_date - 364 days. Find rows within ±14 days; seasonal_analogue_val = their mean (or closest row if none). f) adjusted_analogue = ratio * seasonal_analogue_val. g) forecast = 0.2*last_obs_val + 0.8*adjusted_analogue. 4. If seasonal_gap>21: forecast = last_obs_val (persistence fallback). 5. Clip to [0,inf), write to ./working/prediction.json.", "rationale": "In the long_lag fixed input, 2023-11-18 (652) is in the most recent season (Oct 2023–May 2024) while 2023-04-29 (137) is in the prior season's tail (Oct 2022–May 2023). The recent season is clearly stronger, suggesting November 2024 admissions may exceed November 2023's 652.", "title": "Season-over-season peak ratio for long-lag scaling", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-03-23", "2023-04-29"], "expected": "Season 2 (Oct 2023–May 2024) contains 2023-11-18 (652) and 2024-03-23 (428), so peak2>=652. Season 1 (Oct 2022–May 2023) contains 2023-04-29 (137) at its tail. Since peak2>=652 and Season 1's tail is only 137, ratio=peak2/peak1 is very likely >1, so adjusted_analogue>652 and forecast>574.8 (parent value)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 372.872. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal window average blend of persistence and seasonal analogue for weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. Compute seasonal_target = target_end_date - 364 days.
  4. Find all rows where |date - seasonal_target| <= 14 days.
     - If count >= 1: seasonal_analogue_val = mean of admissions in those rows.
       seasonal_gap = minimum |date - seasonal_target| among those rows.
     - If count == 0: fall back to single closest row (parent behavior).
       seasonal_gap = distance to that single closest row.
     - If no rows at all: forecast = last_obs_val (pure persistence).
  5. Alpha logic (same as parent):
     - Short-lag (lag_days <= 28): compute CV of last min(4, len) values.
       If CV > 0.5, alpha = 0.5; else alpha = 0.8.
     - Long-lag (lag_days > 28): alpha = 0.2.
  6. If seasonal_gap > 21 days: forecast = last_obs_val (pure persistence).
     Else: forecast = alpha * last_obs_val + (1 - alpha) * seasonal_analogue_val.
  7. Clip to [0, inf). Write to ./working/prediction.json.

Applicability: Both short-lag and long-lag origins.
The key improvement over the parent is averaging all rows within a ±14-day window
around the seasonal target date, rather than using a single closest row. This
reduces noise from a single anomalous week and provides a more stable seasonal
level estimate.

Control check trace:
  target_end_date = 2024-11-23, seasonal_target = 2023-11-25
  Rows within ±14 days: 2023-11-11 (462), 2023-11-25 (701)
  seasonal_analogue_val = (462 + 701) / 2 = 581.5
  seasonal_gap = 0 (exact match on 2023-11-25)
  last_obs = 347 (2024-11-09), lag_days = 14 (short-lag)
  Recent 4: [135, 113, 101, 347], mean=174, std≈100.6, CV≈0.578 > 0.5
  alpha = 0.5
  forecast = 0.5 * 347 + 0.5 * 581.5 = 464.25
"""

import json
import os
import pandas as pd
import numpy as np


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Handle edge case: fewer than 2 rows
    if len(df) < 2:
        forecast = float(df.iloc[-1]["admissions"]) if len(df) == 1 else 0.0
        if not np.isfinite(forecast) or forecast < 0:
            forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Step 2: last_obs = last row
    last_obs = df.iloc[-1]
    last_obs_date = last_obs["date"]
    last_obs_val = float(last_obs["admissions"])

    # Step 3: Compute lag_days
    lag_days = (target_end_date - last_obs_date).days

    # Step 4: Find seasonal window average
    seasonal_target = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - seasonal_target).abs()

    # Find all rows within ±14 days of seasonal_target
    window_mask = date_diffs <= pd.Timedelta(days=14)
    window_rows = df[window_mask]

    if len(window_rows) >= 1:
        seasonal_analogue_val = float(window_rows["admissions"].mean())
        # seasonal_gap is the minimum distance among rows in the window
        seasonal_gap = int((window_rows["date"] - seasonal_target).abs().min().days)
    else:
        # Fall back to single closest row (parent behavior)
        idx = date_diffs.idxmin()
        seasonal_analogue_val = float(df.loc[idx, "admissions"])
        seasonal_gap = int(date_diffs.min().days)

    # Step 5: Determine alpha based on lag and volatility
    if lag_days <= 28:
        # Short-lag: volatility-adaptive alpha
        n_vals = min(4, len(df))
        recent_values = df["admissions"].iloc[-n_vals:].values.astype(float)
        if len(recent_values) >= 2 and np.mean(recent_values) > 0:
            cv = np.std(recent_values) / np.mean(recent_values)  # population std
            if cv > 0.5:
                alpha = 0.5
            else:
                alpha = 0.8
        else:
            alpha = 0.8
    else:
        # Long-lag: fixed alpha
        alpha = 0.2

    # Step 6: Compute forecast
    if seasonal_gap > 21:
        # No reliable seasonal analogue, use pure persistence
        forecast = last_obs_val
    else:
        forecast = alpha * last_obs_val + (1 - alpha) * seasonal_analogue_val

    # Step 7: Ensure finite and nonnegative
    forecast = float(forecast)
    if not np.isfinite(forecast) or forecast < 0:
        forecast = 0.0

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
