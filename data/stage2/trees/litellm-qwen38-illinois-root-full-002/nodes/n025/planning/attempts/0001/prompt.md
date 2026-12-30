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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 275.22857142857146, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 450.6, "summary": "The value at the same calendar position one year prior is the best predictor when no recent data exists (long lag) and a reasonable baseline for short lag. Expected effect: captures seasonal timing  | Annual Analogue (Seasonal Naive) forecast for weekly Illinois influenza hospital admissions.\n\nMechanism:\n  - Compute target_end_date minus 365 days.\n  - Find the observation in history closest to th"}, {"node_id": "n004", "status": "PASS", "mae": 265.0857142857143, "summary": "The parent applies seasonal naive to all origins, but for 14-day lag origins the last observed value is a much better predictor than a year-ago value because the current level differs from last year | Lag-adaptive hybrid forecast for weekly Illinois influenza hospital admissions.\n\nMechanism:\n  - Compute target_lag_days = (target_end_date - last_observation_date).days.\n  - If target_lag_days <= 28"}, {"node_id": "n011", "status": "PASS", "mae": 275.17908163265304, "summary": "For long-lag origins (161-203 days), the parent uses a single observation from one year prior. Averaging all available years' observations at the same calendar position (±14 days) reduces variance a | Multi-year seasonal average for long-lag origins in weekly Illinois influenza\nhospital admissions forecasting.\n\nMechanism:\n  - Compute target_lag_days = (target_end_date - last_observation_date).day"}, {"node_id": "n025", "status": "PASS", "mae": 265.0857142857143, "summary": "The parent's multi-year averaging dilutes the seasonal signal by mixing values from years with different peak timing and intensity. The single closest observation at exactly 364 days (52 weeks) prio | 52-week single-year seasonal analogue for long-lag origins in weekly Illinois\ninfluenza hospital admissions forecasting.\n\nMechanism:\n  - Compute target_lag_days = (target_end_date - last_observation"}]
```

# Selected parent result

```json
{"mae": 265.0857142857143, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
52-week single-year seasonal analogue for long-lag origins in weekly Illinois
influenza hospital admissions forecasting.

Mechanism:
  - Compute target_lag_days = (target_end_date - last_observation_date).days.
  - If target_lag_days <= 28: use persistence (last observed value).
    Rationale: when the last observation is very recent, the current level
    is a much better predictor than a year-ago value.
  - If target_lag_days > 28: single-year 52-week seasonal analogue.
    1. Compute anchor = target_end_date - 364 days (exact 52-week offset,
       aligning to the Saturday weekly grid).
    2. Find the observation in history with the smallest absolute date
       difference to anchor.
    3. If the closest observation is within 7 days of anchor, use its value
       directly.
    4. If no observation within 7 days, expand search to 14 days and use
       the closest.
    5. If still no observation within 14 days, fall back to the median of
       all observations in the same calendar month as target_end_date.
    6. If history is empty, prediction = 0.

Rationale for deviation from parent:
  The parent averaged across k=1,2,3 years (±14-day windows), which mixes
  values from years with different peak timing and intensity, diluting the
  seasonal signal. Using the single closest observation at exactly 364 days
  (52 weeks) prior is a more precise seasonal match on the weekly grid,
  recovering the level seen in n004 (MAE 265.09) vs parent's 275.18.

Applicability:
  - Short-lag origins (lag ≤ 28 days): persistence captures the current level.
  - Long-lag origins (lag > 28 days): single-year 52-week analogue.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28:
            # Persistence: use last observed value
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: single-year 52-week seasonal analogue
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()

            # Step 3: check if any observation within 7 days
            within_7 = date_diffs <= pd.Timedelta(days=7)
            if within_7.any():
                # Use the closest observation within 7 days
                idx = date_diffs[within_7].idxmin()
                prediction = float(df.loc[idx, "admissions"])
            else:
                # Step 4: expand to 14 days
                within_14 = date_diffs <= pd.Timedelta(days=14)
                if within_14.any():
                    # Use the closest observation within 14 days
                    idx = date_diffs[within_14].idxmin()
                    prediction = float(df.loc[idx, "admissions"])
                else:
                    # Step 5: fallback to same calendar month median
                    target_month = target_end_date.month
                    mask = df["date"].dt.month == target_month
                    if mask.sum() > 0:
                        prediction = float(df.loc[mask, "admissions"].median())
                    else:
                        # Final fallback: overall median
                        prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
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
{"ancestor_id": "n004", "reason": "repeated_predictions"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
