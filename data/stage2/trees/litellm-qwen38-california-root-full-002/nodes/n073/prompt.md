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

sample_id: n073. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n035-d001", "hypothesis": "For long-lag origins, the parent uses only the nearest prior-year week for target_end_date and discards the current-year spring level available as the latest observation. If the current spring level is above the same prior-year spring week, the prior-year fall analogue is likely biased low for the current season. Adding a damped difference between current and prior spring levels should reduce year-to-year bias while preserving the seasonal analogue as the main anchor.", "implementation_instructions": "Read history.csv and task.json; parse dates; keep finite admissions and date <= issue_date. Let last_date/last_val be the final row and gap = (target_end_date - last_date).days. If gap > 28, compute seasonal_analogue_date = target_end_date - 364 days and select the nearest history row within +/-14 days, ties to earlier date, as S. If S is missing, fall back to the parent long-lag fallback (median of last 4 values, then last_val, then 0). Compute prior_spring_date = last_date - 364 days and select the nearest history row within +/-14 days as P; if P is missing or nonfinite, use forecast = S. Otherwise set C = last_val and forecast = S + 0.25 * (C - P). If C is nonfinite, use S. If gap <= 28, leave the parent short-lag branch unchanged. Clip to 0, replace nonfinite values with the parent fallback or 0, and write prediction.json.", "rationale": "The supplied long_lag case has target_end_date 2024-11-16, nearest prior-year target week 2023-11-18=360, latest observation 2024-04-27=151, and matching prior spring week 2023-04-29=26. The parent predicts 360, ignoring that the current spring level is far higher than the prior spring level. n007 shows widening the prior-year seasonal window changed MAE only slightly, so a different discarded signal, current-year level, is a more targeted change.", "title": "Long-lag level-shifted seasonal analogue", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"], "expected": "gap=203 enters the long branch; S=360, C=151, P=26, so prediction = 360 + 0.25 * (151 - 26) = 391.25."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 516.0285714285715. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Last-observation short lag plus nearest prior-year long lag for weekly
California influenza hospital admissions.

Mechanism:
- Short-lag (gap_days <= 28): forecast = last_admissions (single last observation).
  This preserves the most recent level without dilution from prior weeks.
- Long-lag (gap_days > 28): compute analogue_date = target_end_date - 364 days.
  Select all history rows where abs(date - analogue_date) <= 14 days.
  From those, choose the single row with minimum abs(date - analogue_date),
  breaking ties by earlier date. Forecast = that row's admissions.
  If no rows within ±14 days, fall back to median of last 4 observations,
  then single last observation, then 0.
- Clip to max(0, forecast). Ensure finite.

Deviation from parent: The parent used mean of last two observations for
short-lag and mean of all rows within ±14 days for long-lag. This version
uses the single last observation for short-lag and the single nearest
prior-year row for long-lag, which should reduce dilution from adjacent
off-peak weeks while preserving the seasonal fallback.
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
    issue_date = task.get("issue_date")

    # Coerce admissions to float and drop nonfinite
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")
    df = df.dropna(subset=["admissions"]).reset_index(drop=True)

    # Keep rows with date <= issue_date when issue_date is present
    if issue_date is not None:
        issue_ts = pd.Timestamp(issue_date)
        df = df[df["date"] <= issue_ts].reset_index(drop=True)

    # If no valid rows remain
    if len(df) == 0:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    last_date = df["date"].iloc[-1]
    last_admissions = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: use last observation
        forecast = last_admissions
    else:
        # Long-lag: nearest prior-year analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Select all rows within ±14 days of analogue_date
        date_diffs = (df["date"] - analogue_date).abs()
        mask = date_diffs <= pd.Timedelta(days=14)
        selected = df.loc[mask].copy()

        if len(selected) >= 1:
            # Choose the row with minimum abs(date - analogue_date),
            # breaking ties by earlier date
            selected["diff"] = (selected["date"] - analogue_date).abs()
            selected = selected.sort_values(["diff", "date"]).reset_index(drop=True)
            forecast = float(selected["admissions"].iloc[0])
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
