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

sample_id: n024. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n011-d000", "hypothesis": "The 52-week analogue (target_end_date minus 364 days) captures the specific seasonal week position more accurately than a broad month-window median. For the 7 long-lag origins, using the closest row to the analogue date as the primary estimate should reduce MAE by ~18 points relative to the parent, matching n004's performance on those origins.", "implementation_instructions": "For gap > 14 days: (1) Compute analogue_date = target_end_date - 364 days. (2) Find the row in history whose date is closest to analogue_date. If the absolute distance is <= 21 days, use that row's admissions value as the forecast. (3) If no row is within 21 days, fall back to the parent's multi-year seasonal median: collect rows whose month is in {target_month-1, target_month, target_month+1} (mod 12); if >= 2 rows, use their median. (4) If fewer than 2 seasonal rows, use overall median of all admissions. (5) If history is empty, output 0. Short-lag branch (gap <= 14) remains unchanged: use the last observation's admissions value. All values must be nonnegative and finite.", "rationale": "n004 (52-week analogue chain for long-lag) scored MAE 516.03 while the parent (multi-year seasonal median for long-lag) scored 534.66. The 18.6-point difference is entirely attributable to the 7 long-lag origins since both use identical persistence for the 28 short-lag origins.", "title": "52-week analogue primary for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2024-03-23"], "expected": "Analogue date is 2024-11-16 minus 364 days = 2023-11-18. The calendar row 2023-11-18 has admissions=360 and distance=0 days, so the forecast should be exactly 360.0."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 534.6571428571428. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-year seasonal median for long-lag origins in weekly California influenza
hospital admissions forecasting.

Mechanism:
- If the latest released observation is within 14 days of target_end_date, use it
  directly as a persistence forecast (captures current level for short-lag origins).
- If gap > 14 days (long-lag), determine the target month and collect all rows
  whose calendar month falls within [target_month-1, target_month, target_month+1]
  (mod 12). This captures the seasonal window across all available years.
  If at least 2 rows match, use their median as the forecast.
  If fewer than 2 rows match, fall back to the parent's 52-week analogue chain:
  1. Find the row closest to (target_end_date - 364 days); if within 14 days, use it.
  2. Else use median of rows matching the analogue's ISO week and ISO year.
  3. Else use median of rows from Nov 1 to Jan 31 in the analogue's calendar year.
  4. Else use overall median of all available rows.

This approach is motivated by the observation that for long-lag origins (e.g.,
203-day gap), pooling seasonal observations from multiple years provides a more
robust estimate than relying on a single 52-week analogue, reducing sensitivity
to one anomalous season.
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
        # Long-lag branch: multi-year seasonal median
        target_month = target_end_date.month
        # Build the month window with modular arithmetic (1-based months)
        window_months = set()
        for offset in [-1, 0, 1]:
            m = (target_month - 1 + offset) % 12 + 1
            window_months.add(m)

        # Filter history rows whose month is in the seasonal window
        month_mask = history["date"].dt.month.isin(window_months)
        seasonal_rows = history.loc[month_mask, "admissions"]

        if len(seasonal_rows) >= 2:
            # Primary mechanism for long-lag: median across all years in the window
            forecast = float(seasonal_rows.median())
        else:
            # Fallback to parent's 52-week analogue chain
            analogue_date = target_end_date - timedelta(days=364)
            analogue_ts = pd.Timestamp(analogue_date)

            # Find the row closest to the analogue date
            history["dist_days"] = (history["date"] - analogue_ts).abs().dt.days

            min_dist_idx = history["dist_days"].idxmin()
            min_dist = int(history.loc[min_dist_idx, "dist_days"])

            if min_dist <= 14:
                # Direct 52-week analogue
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
                    mask2 = (history["date"] >= nov_start) & (
                        history["date"] <= jan_end
                    )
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
