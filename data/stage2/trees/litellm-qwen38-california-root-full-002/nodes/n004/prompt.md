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

sample_id: n004. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n001-d000", "hypothesis": "When the latest released observation is within 14 days of target_end_date, the last released week is a direct estimate of current level; using it for the 28 short-lag origins should reduce MAE relative to always using the 52-week analogue, while retaining the parent's seasonal analogue for stale origins.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, sort ascending, and keep rows on or before issue_date if present. If history is empty, write {\"prediction\": 0} and exit. Let latest be the last remaining date and gap=(target_end_date-latest).days. If gap<=14, forecast=float(latest admissions). Else use the parent's seasonal logic: analogue=target_end_date-364 days; if a row within 14 days of analogue exists, use its admissions; else use the median of rows with the analogue ISO week and ISO year; else use the median of rows from Nov 1 to Jan 31 in the analogue year; else use the overall median. If no usable rows, forecast=0. Clamp to finite nonnegative and write {\"prediction\": forecast} to ./working/prediction.json.", "rationale": "The annual analogue parent has aggregate MAE 896.857, whereas the persistence ancestor has 525.771, and 28 of 35 validation origins have target_lag_days=14, so fresh recent data is available for most origins.", "title": "Lag-aware persistence with 52-week seasonal fallback", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25"], "expected": "gap=14 selects the persistence branch, so prediction is 142 from the 2024-11-09 row, not the 2023-11-25 analogue value 459."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 896.8571428571429. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Annual Analogue (52-week prior) forecasting for weekly California influenza hospital admissions.

Mechanism: The value from the same week last year (target_end_date minus 364 days)
captures seasonal peak magnitude. Most accurate when target falls in flu season
(Nov-Feb) and the current season resembles the prior year.

Fallbacks:
- If no row within 14 days of the analogue date: use median of rows matching
  the ISO week number in the analogue's ISO year.
- If no ISO week match: use median of rows from Nov 1 to Jan 31 in the analogue's
  calendar year.
- If history has fewer than 53 rows: use overall median.

Applies to all origins; primary signal for long-lag origins (gap > 60 days)
where recent data is stale.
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

    # Read history
    history = pd.read_csv("./input/history.csv")
    history["date"] = pd.to_datetime(history["date"])
    history = history.sort_values("date").reset_index(drop=True)

    # Compute analogue date: exactly 52 weeks (364 days) before target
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
                # Fallback 3: overall median (e.g., very short history)
                forecast = float(history["admissions"].median())

    # Ensure nonnegative and finite
    forecast = max(0.0, forecast)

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
