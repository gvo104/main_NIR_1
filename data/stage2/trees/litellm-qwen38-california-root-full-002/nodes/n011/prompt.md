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

sample_id: n011. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n004-d001", "hypothesis": "For origins where the last observation is far from the target (gap > 14 days), pooling all observations from the target's calendar month across all available years and taking the median provides a more robust seasonal estimate than a single 52-week analogue, reducing sensitivity to one anomalous season. Expected to improve MAE on the 7 long-lag origins.", "implementation_instructions": "1. Read history.csv and task.json as in the parent. 2. Compute gap = (target_end_date - latest_date).days. 3. If gap <= 14: use the parent's persistence logic (last value) unchanged. 4. If gap > 14: determine the target month (target_end_date.month). Collect all rows where the date's month is within [target_month - 1, target_month, target_month + 1] (mod 12) to capture the seasonal window. If the count of such rows >= 2, set forecast = median of their admissions values. If count < 2, fall back to the parent's 52-week analogue logic (find row closest to target_end_date - 364 days; if within 14 days use it, else ISO-week median, else Nov-Jan median, else overall median). 5. Ensure output is finite and nonnegative. Required inputs: history.csv, task.json. Fallback: if no rows match the month window, use the parent's full analogue chain; if history is empty, output 0.", "rationale": "The long_lag case has a 203-day gap (last obs 2024-04-27, target 2024-11-16); the parent uses a single 52-week analogue (2023-11-18 = 360), but the history also contains November 2022 observations that could provide a second data point for a more stable estimate.", "title": "Multi-year seasonal median for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "forecast equals the median of all history rows whose date falls in the Oct-Nov-Dec window (months 10, 11, 12), which includes 2023-11-18 (360) and any November 2022 rows; this median should differ from the single-value 52-week analogue of 360 unless only one November row exists"}}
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
"""
Lag-aware persistence with 52-week seasonal fallback for weekly California influenza
hospital admissions.

Mechanism:
- If the latest released observation is within 14 days of target_end_date, use it
  directly as a persistence forecast (captures current level for short-lag origins).
- Otherwise, fall back to the parent's 52-week seasonal analogue logic:
  1. Find the row closest to (target_end_date - 364 days); if within 14 days, use it.
  2. Else use median of rows matching the analogue's ISO week and ISO year.
  3. Else use median of rows from Nov 1 to Jan 31 in the analogue's calendar year.
  4. Else use overall median of all available rows.

This hybrid approach exploits the fact that 28 of 35 validation origins have
target_lag_days=14 (fresh data available), while retaining seasonal reasoning
for stale origins where the last observation is far from the target.
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    history = pd.read_csv("./input/history.csv")
    history["date"] = pd.to_datetime(history["date"])
    history = history.sort_values("date").reset_index(drop=True)

    # Keep only rows on or before issue_date (safety filter)
    history = history[history["date"] <= pd.Timestamp(issue_date)].reset_index(
        drop=True
    )

    # If history is empty, write zero and exit
    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    # Compute gap between latest observation and target
    latest_date = history["date"].iloc[-1]
    gap = (target_end_date - latest_date.to_pydatetime()).days

    if gap <= 14:
        # Persistence branch: latest observation is a direct estimate of current level
        forecast = float(history["admissions"].iloc[-1])
    else:
        # Seasonal analogue branch (parent logic)
        analogue_date = target_end_date - timedelta(days=364)
        analogue_ts = pd.Timestamp(analogue_date)

        # Find the row closest to the analogue date
        history["dist_days"] = (history["date"] - analogue_ts).abs().dt.days

        min_dist_idx = history["dist_days"].idxmin()
        min_dist = int(history.loc[min_dist_idx, "dist_days"])

        if min_dist <= 14:
            # Primary mechanism: direct 52-week analogue (tolerance up to 14 days)
            forecast = float(history.loc[min_dist_idx, "admissions"])
        else:
            # Fallback 1: ISO week match in the analogue's ISO year
            iso_year, iso_week, _ = analogue_date.isocalendar()
            iso_cal = history["date"].dt.isocalendar()
            mask = (iso_cal["year"] == iso_year) & (iso_cal["week"] == iso_week)
            candidates = history.loc[mask, "admissions"]

            if len(candidates) > 0:
                forecast = float(candidates.median())
            else:
                # Fallback 2: median of Nov 1 – Jan 31 in the analogue's calendar year
                year = analogue_date.year
                nov_start = pd.Timestamp(year=year, month=11, day=1)
                jan_end = pd.Timestamp(year=year + 1, month=1, day=31)
                mask2 = (history["date"] >= nov_start) & (history["date"] <= jan_end)
                candidates2 = history.loc[mask2, "admissions"]

                if len(candidates2) > 0:
                    forecast = float(candidates2.median())
                else:
                    # Fallback 3: overall median
                    forecast = float(history["admissions"].median())

    # Ensure nonnegative and finite
    if not (forecast == forecast):  # NaN check
        forecast = 0.0
    forecast = max(0.0, float(forecast))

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
