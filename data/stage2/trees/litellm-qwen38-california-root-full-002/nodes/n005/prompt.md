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

sample_id: n005. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n001-d001", "hypothesis": "For long-lag origins where the latest observation is many months before the target, one 52-week analogue can overfit a single season; taking the median of all available prior-year rows near the target's corresponding calendar week preserves seasonal phase while damping one-season noise, potentially lowering MAE on the 7 stale origins.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, sort ascending, and keep rows on or before issue_date if present. If history is empty, write {\"prediction\": 0} and exit. Let gap=(target_end_date-latest_history_date).days. If gap>60, build a candidate set: for k=1,2,... while target_end_date-364*k is at least the first history date, collect admissions from rows within 7 days of that anchor date. If candidates are nonempty, forecast=median(candidates). If no candidates, fall back to the parent's one-year nearest 14-day analogue, then ISO-week median, then Nov 1-Jan 31 median in the prior year, then overall median. If gap<=60, use the parent's original 52-week logic unchanged. No division is used. Clamp to finite nonnegative and write {\"prediction\": forecast} to ./working/prediction.json.", "rationale": "The parent uses only target_end_date minus 364 days (for long_lag, 2023-11-18=360) and discards other same-season rows available in the history, while 7 validation origins have target_lag_days from 161 to 203 days and no fresh autumn observations.", "title": "Multi-year same-week seasonal median for stale targets", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "gap=203 selects the stale seasonal branch; the supplied 2023-11-18 row (360) is included in the candidate set, and prediction is the median of available same-week candidates, or 360 if it is the only candidate."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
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
