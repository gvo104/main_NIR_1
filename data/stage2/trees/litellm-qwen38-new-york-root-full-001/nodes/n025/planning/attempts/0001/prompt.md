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
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 349.74285714285713, "summary": "The most recent observation is the best single estimate of the current level. In short_lag (14-day gap), the last value (55) reflects the current state of season onset and is a reasonable 2-week-ahe | Persistence forecast with seasonal-naive fallback for weekly NY influenza admissions.\n\nMechanism:\n  - If the gap between the last observed date and target_end_date is <= 28 days,\n    use the last ob"}, {"node_id": "n004", "status": "PASS", "mae": 334.0398536576485, "summary": "When gap ≤ 28 days, scaling last year's seasonal value by the ratio of this year's last observation to last year's same-period observation better captures the expected 2-week-ahead level than pure p | Seasonal-ratio short-lag forecast for weekly NY influenza admissions.\n\nMechanism:\n  - If the gap between the last observed date and target_end_date is <= 28 days (short-lag branch):\n    1. Compute t"}, {"node_id": "n011", "status": "PASS", "mae": 324.4021405887049, "summary": "The seasonal ratio can be noisy when recent_last_year is small (early season) or when the ratio is extreme. Taking the geometric mean of the seasonal-ratio prediction and the last observed value (pe | Geometric mean of seasonal-ratio and persistence for weekly NY influenza admissions.\n\nMechanism:\n  - If the gap between the last observed date and target_end_date is <= 28 days (short-lag branch):\n "}, {"node_id": "n025", "status": "PASS", "mae": 329.32536464433946, "summary": "For the 7 origins with 161-203 day gaps, pure seasonal naive discards the current season's intensity at a comparable phase. Scaling last-year target by a sqrt-shrunk, clipped ratio of current phase  | Phase-ratio adjustment for long lag in weekly NY influenza admissions forecasting.\n\nMechanism:\n  - If the gap between the last observed date and target_end_date is <= 28 days (short-lag branch):\n   "}]
```

# Selected parent result

```json
{"mae": 329.32536464433946, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Phase-ratio adjustment for long lag in weekly NY influenza admissions forecasting.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days (short-lag branch):
    1. Compute target_last_year = target_end_date - 364 days.
    2. Find the observation closest to target_last_year; call its value seasonal_val.
    3. Compute last_obs_last_year = last_date - 364 days.
    4. Find the observation closest to last_obs_last_year; call its value recent_last_year.
    5. If recent_last_year > 0: seasonal_ratio_pred = seasonal_val * (last_val / recent_last_year).
       Else: seasonal_ratio_pred = last_val (persistence fallback).
    6. persistence = last_val.
    7. prediction = sqrt(max(seasonal_ratio_pred, 0) * max(persistence, 1)).
    8. Clamp to max(0, prediction).
  - If gap > 28 days (long-lag branch):
    1. target_last_year = target_end_date - 364 days.
    2. seasonal_naive = admissions closest to target_last_year; if missing, seasonal_naive = last_val.
    3. current_phase = last_val.
    4. phase_last_date = last_date - 364 days.
    5. phase_last_year = admissions closest to phase_last_date; if missing, phase_last_year = last_val.
    6. If phase_last_year > 0: raw_ratio = current_phase / phase_last_year, else raw_ratio = 1.
    7. clip_ratio = clip(raw_ratio, 0.25, 4.0); phase_ratio = sqrt(clip_ratio).
    8. ratio_forecast = seasonal_naive * phase_ratio.
    9. prediction = sqrt(max(seasonal_naive, 0) * max(ratio_forecast, 0)).
    10. If nonfinite, fall back to seasonal_naive, then last_val, then 0.

Applicability:
  - Short gaps (<= 28 days): Geometric mean of seasonal-ratio and persistence hedges between
    the seasonal trajectory shape and the most recent level.
  - Long gaps (> 28 days): The last observation is from a different seasonal phase. Instead of
    pure seasonal naive (which ignores current season intensity), we scale the last-year target
    by a sqrt-shrunk, clipped ratio of current phase to last-year phase, then geometrically blend
    with seasonal naive. This captures cases where the current season is much stronger or weaker
    than last year at a comparable phase.

Deviation from plan: None. The implementation follows the direction exactly.
"""

import json
import math
import os
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to observations available by issue_date (safety)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if df.empty:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag branch: geometric mean of seasonal-ratio and persistence
        target_last_year = target_end_date - pd.Timedelta(days=364)

        # Find observation closest to target_last_year
        diffs_seasonal = (df["date"] - target_last_year).abs()
        idx_seasonal = diffs_seasonal.idxmin()
        seasonal_val = float(df["admissions"].iloc[idx_seasonal])

        # Find observation closest to last_date - 364 days
        last_obs_last_year = last_date - pd.Timedelta(days=364)
        diffs_recent = (df["date"] - last_obs_last_year).abs()
        idx_recent = diffs_recent.idxmin()
        recent_last_year = float(df["admissions"].iloc[idx_recent])

        if recent_last_year > 0:
            ratio = last_val / recent_last_year
            seasonal_ratio_pred = seasonal_val * ratio
        else:
            seasonal_ratio_pred = last_val

        persistence = last_val
        prediction = (max(seasonal_ratio_pred, 0.0) * max(persistence, 1.0)) ** 0.5
    else:
        # Long-lag branch: phase-ratio adjustment
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        seasonal_naive = float(df["admissions"].iloc[idx])

        current_phase = last_val

        phase_last_date = last_date - pd.Timedelta(days=364)
        diffs_phase = (df["date"] - phase_last_date).abs()
        idx_phase = diffs_phase.idxmin()
        phase_last_year = float(df["admissions"].iloc[idx_phase])

        if phase_last_year > 0:
            raw_ratio = current_phase / phase_last_year
        else:
            raw_ratio = 1.0

        clip_ratio = min(max(raw_ratio, 0.25), 4.0)
        phase_ratio = math.sqrt(clip_ratio)

        ratio_forecast = seasonal_naive * phase_ratio
        prediction = math.sqrt(max(seasonal_naive, 0.0) * max(ratio_forecast, 0.0))

        # Fallback for nonfinite
        if not math.isfinite(prediction):
            prediction = seasonal_naive
        if not math.isfinite(prediction):
            prediction = last_val
        if not math.isfinite(prediction):
            prediction = 0.0

    # Clamp to nonnegative
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
