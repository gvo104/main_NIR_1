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
[{"node_id": "n000", "status": "PASS", "mae": 275.22857142857146, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 308.63367346938776, "summary": "When recent observations show a clear directional trend (seasonal upswing or decline), a linear fit to the last 6-8 weeks extrapolated to the target date captures the short-term momentum. Best for s | Recent Linear Trend Extrapolation for weekly Illinois influenza hospital admissions.\n\nMechanism:\n- Primary (lag <= 30 days, last_obs > 5): OLS linear fit on last min(8, n) weeks,\n  extrapolated to t"}, {"node_id": "n006", "status": "PASS", "mae": 450.6, "summary": "The value at the same calendar position last year is a more stable predictor than linear trend extrapolation for weekly flu admissions. For the 28 short-lag origins (14-day horizon), the parent's 8- | Annual Analogue (Seasonal Naive) for weekly Illinois influenza hospital admissions.\n\nMechanism:\n- Compute analogue_date = target_end_date - 365 days.\n- Find the row in history whose date is closest "}, {"node_id": "n014", "status": "PASS", "mae": 261.26007257975914, "summary": "When the current flu season's intensity differs from last year's, the raw analogue is systematically biased. Scaling the target's analogue by the ratio of the most recent observation to its own anal | Analogue with year-over-year ratio correction for weekly Illinois influenza hospital admissions.\n\nMechanism:\n1. Compute analogue_date = target_end_date - 365 days.\n2. Find the closest row in history"}, {"node_id": "n031", "status": "PASS", "mae": 258.9058217694874, "summary": "For the 7 long-lag origins (target 5-7 months ahead), the raw last-year analogue ignores whether the current flu season is stronger or weaker than last year's. Scaling the analogue by the ratio of t | Analogue with year-over-year ratio correction and season-peak scaling for weekly Illinois influenza hospital admissions.\n\nMechanism:\n1. Read history.csv and task.json.\n2. Compute target_lag = (targe"}]
```

# Selected parent result

```json
{"mae": 258.9058217694874, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Analogue with year-over-year ratio correction and season-peak scaling for weekly Illinois influenza hospital admissions.

Mechanism:
1. Read history.csv and task.json.
2. Compute target_lag = (target_end_date - last_obs_date).days.
3. Find A = closest history value to (target_end_date - 365) within 42 days. If A is None, fall back to last_obs_value.
4. If target_lag <= 56: use parent's logic (single-week ratio).
   - Find B = closest history value to (last_obs_date - 365) within 42 days.
   - If B > 0: ratio = last_obs_value / B, clamped to [0.2, 5.0]; prediction = A * ratio.
   - Otherwise: prediction = A.
5. If target_lag > 56: season-peak ratio scaling.
   a. Current season window: last 26 weeks of history (from last_obs_date - 182 days to last_obs_date).
   b. current_peak = max admissions in this window.
   c. Prior window: same calendar window shifted back 365 days.
   d. prior_peak = max admissions in history falling in the prior window.
   e. If prior_peak > 0: season_ratio = current_peak / prior_peak, clamped to [0.3, 3.0]. prediction = A * season_ratio.
   f. If prior_peak == 0 or not found: prediction = A (raw analogue fallback).
6. Clamp to max(0, prediction); ensure finite.

Rationale: For long-lag origins (target 5-7 months ahead), the raw last-year analogue ignores
whether the current flu season is stronger or weaker than last year's. Scaling the analogue
by the ratio of the current season's peak to last year's peak at the same calendar window
captures this season-level intensity shift, which the parent's point-level ratio cannot access
when the last observation is in a different season.

Control check (sample n031):
- target_end_date = 2024-11-16, last_obs = 2024-04-27 (86 admissions)
- target_lag = 203 days > 56
- A: analogue_date = 2023-11-17, closest is 2023-11-18 (72), diff=1 day
- Current window: 2023-10-27 to 2024-04-27, current_peak = 216 (2024-03-23)
- Prior window: 2022-10-27 to 2023-04-27, prior_peak = max in that range
- season_ratio = 216 / prior_peak, clamped to [0.3, 3.0]
- prediction = 72 * season_ratio (positive, finite, differs from raw analogue 72)
"""

import json
import os

import numpy as np
import pandas as pd


def find_closest_analogue(df, target_date, max_days=42):
    """Find the row in df closest to target_date within max_days.
    Returns (value, date_diff_days) or (None, None) if no match."""
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs.iloc[idx].days
    if min_diff_days <= max_days:
        return float(df["admissions"].iloc[idx]), min_diff_days
    return None, None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_obs_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])

    # Step 3: Compute analogue for target
    analogue_date = target_end_date - pd.Timedelta(days=365)
    A, A_diff = find_closest_analogue(df, analogue_date, max_days=42)

    if A is None:
        # Fallback - no adequate analogue for target
        prediction = last_obs_value
    else:
        # Step 2: Compute target lag
        target_lag = (target_end_date - last_obs_date).days

        if target_lag <= 56:
            # Short-lag: parent's logic (single-week ratio)
            last_analogue_date = last_obs_date - pd.Timedelta(days=365)
            B, B_diff = find_closest_analogue(df, last_analogue_date, max_days=42)

            if B is not None and B > 0:
                ratio = last_obs_value / B
                ratio = float(np.clip(ratio, 0.2, 5.0))
                prediction = A * ratio
            else:
                prediction = A
        else:
            # Long-lag: season-peak ratio scaling
            # (a) Current season window: last 26 weeks of history
            window_start = last_obs_date - pd.Timedelta(weeks=26)
            window_end = last_obs_date

            # (b) current_peak = max admissions in current window
            current_window = df[
                (df["date"] >= window_start) & (df["date"] <= window_end)
            ]
            if len(current_window) > 0:
                current_peak = float(current_window["admissions"].max())
            else:
                current_peak = last_obs_value

            # (c) Prior window: same calendar window shifted back 365 days
            prior_window_start = window_start - pd.Timedelta(days=365)
            prior_window_end = window_end - pd.Timedelta(days=365)

            # (d) prior_peak = max admissions in history falling in prior window
            prior_window = df[
                (df["date"] >= prior_window_start) & (df["date"] <= prior_window_end)
            ]
            if len(prior_window) > 0:
                prior_peak = float(prior_window["admissions"].max())
            else:
                prior_peak = 0.0

            # (e) Apply season ratio
            if prior_peak > 0:
                season_ratio = current_peak / prior_peak
                season_ratio = float(np.clip(season_ratio, 0.3, 3.0))
                prediction = A * season_ratio
            else:
                # (f) Fallback: raw analogue
                prediction = A

    # Clamp and ensure finite
    prediction = float(prediction)
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
