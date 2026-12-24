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

sample_id: n072. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n035-d000", "hypothesis": "For the 28 origins with a 14-day lag, the parent repeats the latest admission count whenever the latest release is unchanged. The prior flu season's week-over-week change from the same prior-year week to the target week encodes the seasonal ramp. Applying a damped version of that prior-year ratio to the current last observation should improve forecasts when the season is growing or declining and make predictions depend on target_end_date, especially in fall/winter ramps.", "implementation_instructions": "Read history.csv and task.json; parse dates; keep finite admissions and date <= issue_date. Let last_date/last_val be the final row and gap = (target_end_date - last_date).days. If gap <= 28, compute target_analogue = target_end_date - 364 days and last_analogue = last_date - 364 days. For each analogue, select rows within +/-14 days and take the nearest date, ties to earlier date, as prior_target and prior_last. If prior_last is finite and > 1e-9 and prior_target is finite, set r = prior_target / prior_last, clip r to [0.5, 2.0], and forecast = last_val * (0.5 + 0.5 * r). If prior_last is missing or zero but prior_target is available, use forecast = 0.75 * last_val + 0.25 * prior_target. If no prior-year row is available, use last_val. If gap > 28, leave the parent long-lag branch unchanged. Finally clip to 0, replace nonfinite values with last_val or 0, and write prediction.json.", "rationale": "The supplied short_lag case has last row 2024-11-09=142, prior-year same-week 2023-11-11=231, and prior-year target week 2023-11-25=459. The parent outputs 142 and discards the large prior-year seasonal increase, while the planning diagnostic flags repeated predictions from n002. A target-date-dependent seasonal adjustment addresses that weakness without averaging noisy recent weeks, which n016 showed harmful.", "title": "Short-lag seasonally scaled persistence", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "gap=14 enters the short branch; prior_last=231 and prior_target=459, so prediction = 142 * (0.5 + 0.5 * 459 / 231) = 212.08 approximately."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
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
