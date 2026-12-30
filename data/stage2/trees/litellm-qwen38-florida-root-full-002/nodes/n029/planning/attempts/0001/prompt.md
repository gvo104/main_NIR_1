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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 407.74285714285713, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 667.2857142857143, "summary": "Seasonal repetition: admissions at the same week last year approximate the target. Most plausible when seasonal pattern is stable year-over-year; works in both short and long lag regimes. | Annual Analogue forecast for weekly Florida influenza hospital admissions.\n\nMechanism: Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday).\nSearch history for that exact "}, {"node_id": "n005", "status": "PASS", "mae": 369.1582030880902, "summary": "The raw annual analogue ignores that the current epidemic may be stronger or weaker than last year at the same calendar point. Scaling the analogue by the ratio of the most recent observation to its | Scaled seasonal analogue with seasonal-proximity guard for weekly Florida influenza hospital admissions.\n\nMechanism:\n1. Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday"}, {"node_id": "n013", "status": "PASS", "mae": 580.4386687730708, "summary": "For long-lag origins (161-203 day gap, 7/35) the parent uses the raw annual analogue, discarding the current season's trajectory. Comparing the current season's recent 4-week average to the same cal | Season-intensity ratio adjustment for long-lag origins in weekly Florida influenza hospital admissions forecasting.\n\nMechanism:\n1. Read task.json and history.csv.\n2. Compute lookup_date = target_end"}, {"node_id": "n029", "status": "PASS", "mae": 418.0506326496184, "summary": "Using a single observation V for the scale factor (V/E) is sensitive to weekly noise (e.g., a spike week inflates the scale). Averaging the last 2 observations and their 364-day-prior equivalents re | Smoothed 2-observation seasonal scale for short-lag origins in weekly Florida influenza hospital admissions forecasting.\n\nMechanism:\n1. Read task.json and history.csv.\n2. Compute lookup_date = targe"}]
```

# Selected parent result

```json
{"mae": 418.0506326496184, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Smoothed 2-observation seasonal scale for short-lag origins in weekly Florida influenza hospital admissions forecasting.

Mechanism:
1. Read task.json and history.csv.
2. Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday).
3. Find annual analogue A at lookup_date (exact match, then ±14-day nearest, then median fallback).
4. Determine lag: lag_diff = (target_end_date - last_obs_date).days.
5. For short-lag (lag_diff <= 42):
   a. Take the last 2 observations: (d1, v1) and (d2, v2) where d2 is the most recent.
   b. Compute d1_ly = d1 - 364, d2_ly = d2 - 364.
   c. Find E1 at d1_ly and E2 at d2_ly using find_value_at_date (exact, ±14-day nearest).
   d. If both E1 and E2 found and > 0:
      V_avg = (v1 + v2) / 2
      E_avg = (E1 + E2) / 2
      scale = V_avg / E_avg, clamped to [0.2, 5.0]
      forecast = A * scale
   e. If only one E found and > 0, use that single ratio (v_for_that_one / E) clamped to [0.2, 5.0].
   f. If neither found or both zero: forecast = A.
6. For long-lag (lag_diff > 42): forecast = A (no adjustment).
7. Clamp to max(0, forecast).
8. Fallback: if history < 4 rows, use median as A and skip scaling.

Applicability: Averaging the last 2 observations and their 364-day-prior equivalents
reduces variance in the scale factor compared to using a single observation,
producing a more stable forecast when the most recent week may be noisy.

Deviation from parent: The parent used (L - lookup_date).days to classify short vs long lag,
which conflates the observation-to-target gap with the annual cycle position. This
implementation uses (target_end_date - L).days, which directly measures how recent the
data is relative to the forecast target, matching the direction's intent.

Deterministic. No training required. Runs in well under 1 second per origin.
"""

import json
import os
import pandas as pd


def find_value_at_date(df, target_date, window_days=14):
    """Find the admissions value at target_date in df.

    Returns (value, found) where found is True if a match was found
    within window_days of target_date.
    """
    # Exact match
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"]), True

    # ±window_days nearest
    lower = target_date - pd.Timedelta(days=window_days)
    upper = target_date + pd.Timedelta(days=window_days)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    candidates = df[mask].copy()

    if len(candidates) > 0:
        candidates["distance"] = (candidates["date"] - target_date).abs()
        candidates = candidates.sort_values("distance")
        return float(candidates.iloc[0]["admissions"]), True

    return None, False


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback for very short history
    if len(df) < 4:
        A = float(df["admissions"].median())
        forecast = max(0.0, A)
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Step 1: Compute lookup date (52 weeks before target)
    lookup_date = target_end_date - pd.Timedelta(days=364)

    # Step 2: Find annual analogue A
    A, found_A = find_value_at_date(df, lookup_date, window_days=14)
    if not found_A:
        A = float(df["admissions"].median())

    # Step 3: Get last observation date
    L = df.iloc[-1]["date"]

    # Step 4: Determine lag (gap between last observation and target)
    lag_diff = (target_end_date - L).days

    if lag_diff <= 42:
        # Short-lag: smoothed 2-observation scale
        # Step 5a: Last 2 observations (d1 is second-to-last, d2 is most recent)
        d1 = df.iloc[-2]["date"]
        v1 = float(df.iloc[-2]["admissions"])
        d2 = df.iloc[-1]["date"]
        v2 = float(df.iloc[-1]["admissions"])

        # Step 5b: Last-year-equivalent dates
        d1_ly = d1 - pd.Timedelta(days=364)
        d2_ly = d2 - pd.Timedelta(days=364)

        # Step 5c: Find E1 and E2
        E1, found_E1 = find_value_at_date(df, d1_ly, window_days=14)
        E2, found_E2 = find_value_at_date(df, d2_ly, window_days=14)

        # Step 5d/e/f
        if found_E1 and found_E2 and E1 > 0 and E2 > 0:
            V_avg = (v1 + v2) / 2.0
            E_avg = (E1 + E2) / 2.0
            scale = V_avg / E_avg
            scale = max(0.2, min(5.0, scale))
            forecast = A * scale
        elif found_E1 and E1 > 0:
            scale = v1 / E1
            scale = max(0.2, min(5.0, scale))
            forecast = A * scale
        elif found_E2 and E2 > 0:
            scale = v2 / E2
            scale = max(0.2, min(5.0, scale))
            forecast = A * scale
        else:
            forecast = A
    else:
        # Long-lag: no adjustment, use raw annual analogue
        forecast = A

    # Step 7: Clamp to nonnegative
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```
