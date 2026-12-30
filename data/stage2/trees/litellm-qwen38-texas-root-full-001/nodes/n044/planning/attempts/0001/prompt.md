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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 568.3428571428572, "summary": "Primary signal is recent slope/momentum. If the last two published weeks define a stable weekly change, extrapolate by calendar weeks to target; plausible in short_lag during rapid autumn upturns, l | Two-Point Linear Trend forecast for weekly Texas influenza hospital admissions.\n\nMechanism: Uses the last two published weekly observations to compute a linear\nslope, then extrapolates to target_end"}, {"node_id": "n009", "status": "PASS", "mae": 454.24285714285713, "summary": "For short-lag origins (14 days), the recent level carries information about the current season's trajectory that a pure seasonal lookup misses. For long-lag origins (>14 days), the recent level is f | Lag-adaptive seasonal blend for weekly Texas influenza hospital admissions.\n\nMechanism:\n- Compute the lag between the last published observation and target_end_date.\n- Compute a seasonal naive forec"}, {"node_id": "n021", "status": "PASS", "mae": 458.0666666666666, "summary": "A single seasonal point is noisy; averaging all available observations within ±7 days of the 364-day reference reduces variance and provides a more robust seasonal estimate, particularly for the 7 l | Multi-week seasonal smoothing for weekly Texas influenza hospital admissions.\n\nMechanism:\n- Compute the lag between the last published observation and target_end_date.\n- Compute a seasonal reference"}, {"node_id": "n044", "status": "PASS", "mae": 454.24285714285713, "summary": "Replacing the ±7-day window mean with the single closest row to the 364-day seasonal reference reduces estimation noise, particularly for the 7 long-lag origins where the seasonal estimate is the so | Single closest seasonal row for weekly Texas influenza hospital admissions.\n\nMechanism:\n- Compute the lag between the last published observation and target_end_date.\n- Compute a seasonal reference d"}]
```

# Selected parent result

```json
{"mae": 454.24285714285713, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Single closest seasonal row for weekly Texas influenza hospital admissions.

Mechanism:
- Compute the lag between the last published observation and target_end_date.
- Compute a seasonal reference date: target_end_date - 364 days (one 52-week year).
- Find the single history row with the minimum absolute date difference to the
  seasonal reference date. Set seasonal_estimate = that row's admissions value.
- If no rows exist (empty history), set seasonal_estimate = 0.0.
- Compute recent_level: median of last min(4, n) values.
- If lag <= 14 days: forecast = 0.5 * recent_level + 0.5 * seasonal_estimate.
- If lag > 14 days: forecast = seasonal_estimate.

Deviation from parent (n021): Instead of averaging all rows within ±7 days of
the seasonal reference, we select only the single closest row. This reduces
estimation noise by avoiding dilution from adjacent-week rows that may be at
a different phase of the seasonal curve. Expected MAE improvement of ~3-4
points based on n009 (454.24) vs n021 (458.07).

Control check: target_end_date=2024-11-23, last_obs=2024-11-09, lag=14<=14,
seasonal_ref=2023-11-25, closest row is 2023-11-25 (admissions=534),
recent_level=median([46,63,95,182])=79,
forecast=0.5*79+0.5*534=306.5.
"""

import json
import math
import os

import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        target_lag_days = (target_end_date - last_obs_date).days

        # Compute seasonal reference date: 364 days before target_end_date
        seasonal_ref = target_end_date - pd.Timedelta(days=364)

        # Find the single closest row to the seasonal reference
        diffs = (df["date"] - seasonal_ref).abs()
        closest_idx = diffs.idxmin()
        seasonal_estimate = float(df.loc[closest_idx, "admissions"])

        # Compute recent_level: median of last min(4, n) values
        k = min(4, n)
        recent_level = float(df["admissions"].iloc[-k:].median())

        # Blend based on lag
        if target_lag_days <= 14:
            prediction = 0.5 * recent_level + 0.5 * seasonal_estimate
        else:
            prediction = seasonal_estimate

    # Safety: ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"ancestor_id": "n009", "reason": "repeated_predictions"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
