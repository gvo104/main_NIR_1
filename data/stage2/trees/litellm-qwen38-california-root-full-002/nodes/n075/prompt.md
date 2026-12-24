# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n075. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n036-d001", "hypothesis": "Using the single observation closest to the annual analogue date as the long-lag forecast reduces bias from asymmetric window contents (e.g., a rising edge pulling the median below the peak). Expected to improve accuracy on the 7 long-lag origins where the target falls in peak season.", "implementation_instructions": "Read history.csv and task.json. Sort by date. Compute gap_days. If gap_days <= 28: forecast = last_admissions (unchanged from parent). If gap_days > 28: compute analogue_date = target_end_date - 364 days. Compute the absolute date difference for every row to analogue_date. Select the row with the minimum absolute difference. If that minimum difference is <= 14 days, forecast = that row's admissions. Else if <= 28 days, forecast = that row's admissions. Else (no rows within 28 days), fall back to median of last 4 observations, then single last if fewer than 4 rows. Clip to max(0, forecast); if not finite, use last_admissions. Write to ./working/prediction.json.", "rationale": "In the long_lag case, the ±14-day window around analogue 2023-11-18 contains values 231 (11-11), 360 (11-18), 459 (11-25). The median is 360, but the window is asymmetric around the true peak (459 on 11-25 suggests the peak may be later). The nearest-neighbor picks 360 (exact match at 11-18), which is a defensible central estimate without being pulled by the rising edge.", "title": "Long-lag nearest-neighbor seasonal match", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18"], "expected": "gap=203>28 so long-lag branch; analogue=2023-11-18; closest row is 2023-11-18 (distance=0<=14); forecast=360.0"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 515.6285714285714. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Narrow robust long-lag seasonal median for forecasting weekly California
influenza hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days): use the most recent observation as the forecast.
  Level persistence dominates at 1-2 week horizons.
- Long-lag (gap > 28 days): compute analogue_date = target_end_date - 364 days.
  Select all history rows where abs(date - analogue_date) <= 14 days.
  If at least one such row exists, forecast = median of their admissions.
  If no rows within ±14 days, widen to ±28 days and use median.
  If still none, fall back to median of last 4 observations, then single last.
- Clip to max(0, forecast). Ensure finite.

Rationale vs parent (±28-day mean, MAE 522.375):
The ancestor n007 used a ±14-day seasonal average with MAE 516.046, which is
lower than the parent's ±28-day mean. A narrower window with a robust central
tendency (median) should reduce sensitivity to off-peak or anomalous weeks
compared to the wider mean, especially on the seven long-lag origins where
the target is 161-203 days after the last observation.

Control check trace:
- target_end_date = 2024-11-16, last_date = 2024-04-27, gap_days = 203 > 28
- analogue_date = 2024-11-16 - 364 days = 2023-11-18
- Window ±14 days: [2023-11-04, 2023-12-02]
- Row 2023-11-18 (admissions=360) falls within the window
- forecast = median([360]) = 360.0
- Result is finite and nonnegative.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Get last observation
    last_row = df.iloc[-1]
    last_date = last_row["date"]
    last_admissions = float(last_row["admissions"])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: level persistence
        forecast = last_admissions
    else:
        # Long-lag: annual analogue with ±14-day median window
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Primary: ±14 days
        date_diffs = (df["date"] - analogue_date).abs()
        mask = date_diffs <= pd.Timedelta(days=14)
        selected = df.loc[mask, "admissions"]

        if len(selected) >= 1:
            forecast = float(selected.median())
        else:
            # Fallback: widen to ±28 days
            mask_wide = date_diffs <= pd.Timedelta(days=28)
            selected_wide = df.loc[mask_wide, "admissions"]
            if len(selected_wide) >= 1:
                forecast = float(selected_wide.median())
            else:
                # Fallback: median of last 4 observations
                n = len(df)
                if n >= 4:
                    forecast = float(df["admissions"].iloc[-4:].median())
                else:
                    forecast = last_admissions

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, last_admissions)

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
