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
[{"node_id": "n000", "status": "PASS", "mae": 407.74285714285713, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 667.2857142857143, "summary": "Seasonal repetition: admissions at the same week last year approximate the target. Most plausible when seasonal pattern is stable year-over-year; works in both short and long lag regimes. | Annual Analogue forecast for weekly Florida influenza hospital admissions.\n\nMechanism: Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday).\nSearch history for that exact "}, {"node_id": "n005", "status": "PASS", "mae": 369.1582030880902, "summary": "The raw annual analogue ignores that the current epidemic may be stronger or weaker than last year at the same calendar point. Scaling the analogue by the ratio of the most recent observation to its | Scaled seasonal analogue with seasonal-proximity guard for weekly Florida influenza hospital admissions.\n\nMechanism:\n1. Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday"}, {"node_id": "n012", "status": "PASS", "mae": 431.65526702857136, "summary": "The parent's single-observation ratio V/E is high-variance when the last observation is an outlier (e.g., 347 after a run of 53-135). Using a recency-weighted mean of the last 3 YoY ratios reduces s | Multi-observation recency-weighted scale factor for weekly Florida influenza hospital admissions.\n\nMechanism:\n1. Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday).\n2. F"}, {"node_id": "n027", "status": "PASS", "mae": 402.4823738883364, "summary": "For short-lag origins (14 days, 28 of 35), the most recent observation carries strong level information that the pure seasonal analogue discards. Blending persistence with the scaled analogue, weigh | Lag-adaptive persistence-analogue blend for weekly Florida influenza hospital admissions.\n\nMechanism:\n1. Compute lag_days = (target_end_date - last_obs_date).days\n2. Persistence P = last observation"}]
```

# Selected parent result

```json
{"mae": 402.4823738883364, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Lag-adaptive persistence-analogue blend for weekly Florida influenza hospital admissions.

Mechanism:
1. Compute lag_days = (target_end_date - last_obs_date).days
2. Persistence P = last observation value
3. Scaled analogue S:
   a. lookup_date = target_end_date - 364 days
   b. Find A at lookup_date (exact, ±14-day nearest, median fallback)
   c. Find E at (last_obs_date - 364) with ±14-day window
   d. If E > 0 and |d1_ly - lookup_date| <= 42: S = A * clamp(last_obs/E, 0.2, 5.0)
   e. Else: S = A
4. w = min(1.0, lag_days / 56.0)
5. forecast = (1 - w) * P + w * S
6. Clamp to max(0, forecast)

Rationale: For short-lag origins (14 days, 28 of 35), the most recent observation
carries strong level information that the pure seasonal analogue discards. Blending
persistence with the scaled analogue, weighted by lag distance (w = min(1, lag/56)),
should improve MAE on the dominant short-lag subset while preserving the analogue
for long-lag origins where persistence is stale.
"""

import json
import os
import pandas as pd


def find_value_at_date(df, target_date, window_days=14):
    """Find the admissions value at target_date in df.

    Returns (value, found) where found is True if a match was found
    within window_days of target_date.
    """
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"]), True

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
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Step 3a: Compute lookup date (52 weeks before target)
    lookup_date = target_end_date - pd.Timedelta(days=364)

    # Step 3b: Find annual analogue A
    A, found_A = find_value_at_date(df, lookup_date, window_days=14)
    if not found_A:
        if len(df) > 0:
            A = float(df["admissions"].median())
        else:
            A = 0.0

    # Fallback: if no observations at all
    if len(df) == 0:
        forecast = A
    else:
        # Step 2: Persistence
        last_obs_date = df.iloc[-1]["date"]
        last_obs_val = float(df.iloc[-1]["admissions"])
        P = last_obs_val

        # Step 1: lag_days
        lag_days = (target_end_date - last_obs_date).days

        # Step 3c: Find E at (last_obs_date - 364)
        d1_ly = last_obs_date - pd.Timedelta(days=364)
        E, found_E = find_value_at_date(df, d1_ly, window_days=14)

        # Step 3d-e: Compute S
        if found_E and E > 0:
            proximity_days = abs((d1_ly - lookup_date).days)
            if proximity_days <= 42:
                ratio = last_obs_val / E
                ratio = max(0.2, min(5.0, ratio))
                S = A * ratio
            else:
                S = A
        else:
            S = A

        # Step 4: Lag-adaptive weight
        w = min(1.0, lag_days / 56.0)

        # Step 5: Blend
        forecast = (1.0 - w) * P + w * S

    # Step 6: Clamp to nonnegative
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"message": "planner must return exactly 2 directions", "reason": "response_format"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
