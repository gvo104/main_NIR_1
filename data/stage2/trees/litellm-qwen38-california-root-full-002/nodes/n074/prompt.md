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

sample_id: n074. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n036-d000", "hypothesis": "Averaging the last two weekly observations reduces single-week noise in the level estimate while preserving responsiveness to seasonal changes. Expected to lower MAE on the 28 short-lag origins where the last observation may be a local spike or dip.", "implementation_instructions": "Read history.csv and task.json as in parent. Sort by date. Compute gap_days = (target_end_date - last_date).days. If gap_days <= 28: take the last two rows' admissions and set forecast = their arithmetic mean. Fallback: if only one row exists, use that single value. If gap_days > 28: retain the parent's long-lag logic unchanged (analogue_date = target_end_date - 364d; median of rows within ±14d; widen to ±28d; then median of last 4; then single last). Clip forecast to max(0, forecast); if not finite, use last_admissions. Write to ./working/prediction.json.", "rationale": "In the short_lag case, recent values are 30, 30, 70, 130, 89, 142 showing week-to-week volatility of ±40+. A single observation at a local extremum (e.g., 142 after a dip to 89) overstates the true level; the mean of the last two (115.5) is more robust.", "title": "Short-lag mean of last 2 observations", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-02", "2024-11-09"], "expected": "gap=14<=28 so short-lag branch taken; last two admissions are 89 and 142; forecast = (89+142)/2 = 115.5"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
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
