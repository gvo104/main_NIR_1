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

sample_id: n052. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n025-d000", "hypothesis": "When the latest released observation is within 14 days of target_end_date, that week is the best available current-level signal; using only it should lower MAE on the 28 short-lag origins by avoiding dilution with older, possibly different-level weeks.", "implementation_instructions": "Implement a full program that reads ./input/task.json and ./input/history.csv, parses target_end_date, sorts history by date, and keeps only rows on or before issue_date. If history is empty, write prediction 0. Compute gap in days from the latest released date to target_end_date. If gap <= 14, replace the parent short-lag weighted average with forecast equal to the admissions value of the latest row; do not use older weeks. If gap > 14, keep the parent long-lag logic unchanged. No ratios or denominators are used. Coerce the result to float; if it is NaN or infinite, use 0; clamp negative values to 0; write ./working/prediction.json as a JSON object with prediction set to that number. No external data or randomness.", "rationale": "Ancestor n004 with lag-aware persistence had aggregate MAE 516.03, below parent n025's 656.86. In fixed short_lag, the parent's 3-week weighted value would be 0.5*142 + 0.3*89 + 0.2*130 = 123.7, while the latest 2024-11-09 value is 142.", "title": "Short-lag latest-week persistence", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09"], "expected": "Short-lag branch triggers because 2024-11-09 to target_end_date 2024-11-23 is 14 days, and prediction equals 142.0, the admissions value on 2024-11-09."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 656.8628571428571. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Weighted 3-week average for short-lag origins in weekly California influenza
hospital admissions forecasting.

Mechanism:
- If the latest released observation is within 14 days of target_end_date
  (short-lag), compute a weighted average of the last 3 observations with
  weights 0.5 (most recent), 0.3 (second most recent), 0.2 (third most recent).
  This reduces single-week reporting noise while preserving responsiveness.
  If only 2 rows exist, use weights 0.6/0.4. If only 1 row, use pure persistence.
- If gap > 14 days (long-lag), use the parent's multi-year seasonal median:
  collect all rows whose calendar month falls within [target_month-1,
  target_month, target_month+1] (mod 12). If at least 2 rows match, use
  their median. Otherwise fall back to the 52-week analogue chain:
  1. Row closest to (target_end_date - 364 days) within 14 days.
  2. Median of rows matching the analogue's ISO week and ISO year.
  3. Median of rows from Nov 1 to Jan 31 in the analogue's calendar year.
  4. Overall median of all available rows.

All values are clamped to be nonnegative and finite.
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
        # Short-lag branch: weighted average of last 3 observations
        n = len(history)
        last_val = float(history["admissions"].iloc[-1])

        if n >= 3:
            second_last = float(history["admissions"].iloc[-2])
            third_last = float(history["admissions"].iloc[-3])
            forecast = 0.5 * last_val + 0.3 * second_last + 0.2 * third_last
        elif n == 2:
            second_last = float(history["admissions"].iloc[-2])
            forecast = 0.6 * last_val + 0.4 * second_last
        else:
            forecast = last_val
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
            # Fallback to 52-week analogue chain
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
