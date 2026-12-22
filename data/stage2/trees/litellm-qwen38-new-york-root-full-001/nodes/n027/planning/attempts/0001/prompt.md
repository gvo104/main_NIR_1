# Planning contract

Select K independently implementable directions for the supplied parent. Base the selection on the released data, the parent's code and aggregate score, and the ancestor path. A score difference is evidence about overall performance, not about why or on which dates a method failed.

For a successful parent, compare plausible predictive signals and assumptions before selecting the directions. Ask what information the parent discards and which methods could use it at the measured lead times. Prefer alternatives whose core forecast mechanisms differ when supported by the inputs. A change to a window, weight, or switch between the same estimates is a refinement. Retain refinements with a concrete expected benefit. For a failed parent, propose repairs to the failing operation that preserve its interface and intended method.

Use only rows released by the issue date. Resolve dates and horizons on the calendar. For a learned method, state how historical training features match the information and horizon available at forecast time. Provide a fallback for missing prerequisites, including zero denominators whenever relevant.

Each direction must use one supplied fixed input as its check. Use its case ID and list one to three distinct observation dates shown in its recent or calendar rows. These dates must be available to the forecast on that input. State the expected branch or a verifiable result on that case. Use the actual dates and values in the supplied cases. Prefer a branch or invariant when exact forecast arithmetic is cumbersome. Do not invent a separate dated example.

Return only one JSON object with the top-level key "directions" containing exactly K elements. Each element must have exactly the following fields:

```json
{
  "title": "<short name>",
  "hypothesis": "<signal, expected effect and when>",
  "rationale": "<one observation from the supplied context>",
  "implementation_instructions": "<steps, required inputs and fallback>",
  "check": {
    "case_id": "<short_lag or long_lag>",
    "observation_dates": ["<YYYY-MM-DD from that case>"],
    "expected": "<one short statement of branch or expected result>"
  }
}
```

Keep the directions concise. Each text field has a 3000-character limit, except titles (120) and the check expectation (400). Output the final object directly, without a Markdown fence.

K = 2

# Task

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released inputs

history.csv columns: date (Saturday), admissions (nonnegative integer)
Representative released history at the first validation origin:
- issue_date: 2024-09-25
- reference_date: 2024-09-28
- target_end_date: 2024-10-05
- rows: 83
- date range: 2022-10-01 through 2024-04-27

Representative history.csv rows:
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 349.74285714285713, "summary": "The most recent observation is the best single estimate of the current level. In short_lag (14-day gap), the last value (55) reflects the current state of season onset and is a reasonable 2-week-ahe | Persistence forecast with seasonal-naive fallback for weekly NY influenza admissions.\n\nMechanism:\n  - If the gap between the last observed date and target_end_date is <= 28 days,\n    use the last ob"}, {"node_id": "n005", "status": "PASS", "mae": 356.9035169013593, "summary": "When gap > 28 days, using the geometric mean of last year's seasonal value and the last observed value provides a more robust forecast than last year's value alone, because it incorporates current-y | Geometric-mean seasonal blend for long-lag forecasting of weekly NY influenza admissions.\n\nMechanism:\n  - If the gap between the last observed date and target_end_date is <= 28 days,\n    use the las"}, {"node_id": "n012", "status": "PASS", "mae": 350.37142857142857, "summary": "Averaging the 3 observations centered on target_end_date minus 364 days reduces single-week noise in the seasonal anchor, improving long-lag forecasts where the seasonal reference is the dominant si | Seasonal 3-week window average for long-lag forecasting of weekly NY influenza admissions.\n\nMechanism:\n  - If the gap between the last observed date and target_end_date is <= 28 days,\n    use the la"}, {"node_id": "n027", "status": "PASS", "mae": 298.57142857142856, "summary": "In short-lag origins (14-day gap), the flu season is often in a dynamic phase (rising onset or falling recovery). Pure persistence ignores the recent momentum. A damped trend prediction = last_val + | Damped trend for short-lag, seasonal 3-week window average for long-lag\nforecasting of weekly NY influenza admissions.\n\nMechanism:\n  - If the gap between the last observed date and target_end_date i"}]
```

# Selected parent result

```json
{"mae": 298.57142857142856, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Damped trend for short-lag, seasonal 3-week window average for long-lag
forecasting of weekly NY influenza admissions.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days
    (short-lag branch):
      a. If at least 2 observations exist:
         prediction = last_val + 0.5 * (last_val - prev_val)
         where prev_val is the second-to-last admissions value.
      b. If only 1 observation exists:
         prediction = last_val (persistence fallback).
  - If the gap > 28 days (long-lag branch):
      a. Compute anchor = target_end_date - 364 days.
      b. Find the observation in history whose date is closest to anchor - 7 days.
      c. Find the observation in history whose date is closest to anchor.
      d. Find the observation in history whose date is closest to anchor + 7 days.
      e. prediction = mean of the 3 collected values.
      f. Fallback if no observations found: prediction = last_val.
  - Clamp prediction to max(0, prediction).

Rationale:
  In short-lag origins (14-day gap), the flu season is often in a dynamic phase
  (rising onset or falling recovery). Pure persistence ignores recent momentum.
  A damped trend prediction = last_val + 0.5*(last_val - prev_val) captures half
  the recent weekly change, reducing error when the season is trending consistently,
  while the 0.5 damping limits over-extrapolation at peaks or troughs.

  In long-lag origins, the seasonal 3-week window average around the same time
  last year provides the dominant signal.

Control check (sample n012):
  - target_end_date = 2024-11-23, last_date = 2024-11-09, gap = 14 days <= 28
  - last_val = 55, prev_val = 15
  - prediction = 55 + 0.5 * (55 - 15) = 55 + 20 = 75.0
"""

import json
import os
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag branch: damped trend
        if len(df) >= 2:
            prev_val = float(df["admissions"].iloc[-2])
            prediction = last_val + 0.5 * (last_val - prev_val)
        else:
            prediction = last_val
    else:
        # Long-lag branch: 3-week window average around seasonal anchor
        anchor = target_end_date - pd.Timedelta(days=364)

        target_dates = [
            anchor - pd.Timedelta(days=7),
            anchor,
            anchor + pd.Timedelta(days=7),
        ]

        values = []
        for td in target_dates:
            diffs = (df["date"] - td).abs()
            idx = diffs.idxmin()
            values.append(float(df["admissions"].iloc[idx]))

        if len(values) > 0:
            prediction = sum(values) / len(values)
        else:
            prediction = last_val

    # Clamp to nonnegative
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
