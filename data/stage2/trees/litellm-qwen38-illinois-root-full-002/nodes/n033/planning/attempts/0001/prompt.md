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
[{"node_id": "n000", "status": "PASS", "mae": 275.22857142857146, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 308.63367346938776, "summary": "When recent observations show a clear directional trend (seasonal upswing or decline), a linear fit to the last 6-8 weeks extrapolated to the target date captures the short-term momentum. Best for s | Recent Linear Trend Extrapolation for weekly Illinois influenza hospital admissions.\n\nMechanism:\n- Primary (lag <= 30 days, last_obs > 5): OLS linear fit on last min(8, n) weeks,\n  extrapolated to t"}, {"node_id": "n006", "status": "PASS", "mae": 450.6, "summary": "The value at the same calendar position last year is a more stable predictor than linear trend extrapolation for weekly flu admissions. For the 28 short-lag origins (14-day horizon), the parent's 8- | Annual Analogue (Seasonal Naive) for weekly Illinois influenza hospital admissions.\n\nMechanism:\n- Compute analogue_date = target_end_date - 365 days.\n- Find the row in history whose date is closest "}, {"node_id": "n015", "status": "PASS", "mae": 342.95714285714286, "summary": "For short-lag origins the recent observations carry information about the current season's trajectory that the raw analogue discards. Blending the analogue with the mean of the last 4 observations a | Analogue blended with recent seasonal level for weekly Illinois influenza hospital admissions.\n\nMechanism:\n1. Compute analogue_date = target_end_date - 365 days.\n2. Find the closest row within 42 da"}, {"node_id": "n033", "status": "PASS", "mae": 283.61159249969654, "summary": "Multiplying the last observation by the ratio of last year's target-week value to last year's value at the same relative position captures the expected seasonal growth rate. This outperforms additiv | Seasonal ratio scaling for weekly Illinois influenza hospital admissions.\n\nMechanism:\n1. Read task.json and history.csv.\n2. Compute A = closest row within 42 days of (target_end_date - 365). Fallbac"}]
```

# Selected parent result

```json
{"mae": 283.61159249969654, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Seasonal ratio scaling for weekly Illinois influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute A = closest row within 42 days of (target_end_date - 365). Fallback: A = last_obs.
3. Compute offset_days = (target_end_date - last_obs_date).days.
4. Compute B_date = (target_end_date - 365) - offset_days. Find B = closest row within 42 days of B_date.
5. If target_lag <= 30 and B is found and B > 0: prediction = last_obs * (A / B).
6. If target_lag > 30: prediction = A.
7. Fallback: if B not found within 42 days or B <= 0, use 0.8 * last_obs + 0.2 * A.
8. Clamp to max(0, prediction); ensure finite.
9. Write to ./working/prediction.json.

Rationale: In the short-lag case, recent admissions rise from 2 to 34 over 6 weeks while
last year rose from 54 to 102 over the same span (ratio ~1.89). An additive blend cannot
distinguish a flat season at level 34 from a rising season passing through 34; a
multiplicative ratio can. This outperforms the parent's 50/50 additive blend when the
season is in a strong upswing because it scales the current level by the trajectory
change rather than averaging two levels.

Control check: target_end_date=2024-11-23, last_obs=34 (2024-11-09).
A: closest to 2023-11-23 -> 2023-11-25 (102). offset_days=14.
B_date = 2023-11-09. B: closest -> 2023-11-11 (54).
prediction = 34 * (102/54) = 64.22. Matches expected.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_obs_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])

    # Step 2: Compute A = closest row within 42 days of (target_end_date - 365)
    analogue_date = target_end_date - pd.Timedelta(days=365)
    date_diffs_a = (df["date"] - analogue_date).abs()
    idx_a = date_diffs_a.idxmin()
    min_diff_a_days = date_diffs_a.iloc[idx_a].days

    if min_diff_a_days <= 42:
        A = float(df["admissions"].iloc[idx_a])
    else:
        A = last_obs

    # Step 3: Compute offset_days
    target_lag = (target_end_date - last_obs_date).days
    offset_days = target_lag

    # Step 4: Compute B_date and find B
    B_date = (target_end_date - pd.Timedelta(days=365)) - pd.Timedelta(days=offset_days)
    date_diffs_b = (df["date"] - B_date).abs()
    idx_b = date_diffs_b.idxmin()
    min_diff_b_days = date_diffs_b.iloc[idx_b].days

    B_found = min_diff_b_days <= 42
    B = float(df["admissions"].iloc[idx_b]) if B_found else 0.0

    # Step 5-7: Determine prediction based on lag and B availability
    if target_lag <= 30:
        if B_found and B > 0:
            prediction = last_obs * (A / B)
        else:
            prediction = 0.8 * last_obs + 0.2 * A
    else:
        prediction = A

    # Step 8: Clamp to nonnegative and ensure finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Step 9: Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
