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
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 672.8857142857142, "summary": "Primary signal is short-run level/persistence. When the latest observation is close to target_end_date, the mean of the last three published weekly values approximates the target week; strongest in  | Recent Three-Week Average for Texas influenza hospital admissions.\n\nMechanism: Forecast = max(0, mean of the last 3 published weekly admissions).\nWhen fewer than 3 rows are available, use the mean o"}, {"node_id": "n004", "status": "PASS", "mae": 514.2857142857143, "summary": "The most recent published observation is the best single predictor for weekly influenza admissions when the lag to target is short (14 days). The 3-week average dilutes the signal by mixing in older | Last-observation persistence for Texas influenza hospital admissions.\n\nMechanism: Forecast = max(0, admissions of the last published weekly observation\non or before issue_date). This is the simplest"}, {"node_id": "n010", "status": "PASS", "mae": 359.0496070596652, "summary": "Flu admissions follow an annual path. The prior-year ratio from the latest week to the target week estimates the seasonal step while respecting the better last-observation signal over multi-week ave | Prior-year ratio seasonal scale for Texas influenza hospital admissions.\n\nMechanism: The forecast uses a prior-year ratio to scale the latest observation\nto estimate the seasonal step to the target "}, {"node_id": "n023", "status": "PASS", "mae": 479.80280796246683, "summary": "Computing the seasonal ratio from up to 2 prior years and averaging them provides a more robust estimate of the year-over-year seasonal shape, reducing the impact of any single year's atypical patte | Multi-year seasonal ratio averaging for Texas influenza hospital admissions.\n\nMechanism: For each year_offset in [1, 2]:\n- Compute target_y = target_end_date - year_offset years\n- Compute d0_y = d0 "}]
```

# Selected parent result

```json
{"mae": 479.80280796246683, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Multi-year seasonal ratio averaging for Texas influenza hospital admissions.

Mechanism: For each year_offset in [1, 2]:
- Compute target_y = target_end_date - year_offset years
- Compute d0_y = d0 - year_offset years
- Find T_y = nearest row to target_y (windows 7, 14, 21)
- Find L_y = nearest row to d0_y (same windows)
- If both found and L_y > 0, compute r_y = T_y / L_y

Collect all valid r_y values. If count >= 1: r_avg = mean of valid r_y values.
Clip r_avg to [0.25, 4]. prediction = max(0, v0 * r_avg).

Fallbacks: if no valid ratio from any year, fall back to parent's single-year logic
(use T_1 directly if available, else v0, else 0). If no history, predict 0.

Rationale: Averaging ratios from up to 2 prior years provides a more robust
estimate of the year-over-year seasonal shape, reducing the impact of any
single year's atypical pattern. This is especially beneficial on long-lag
origins where the ratio is large and a single year's noise is amplified by the level.

No material deviation from the selected planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_row(df, target_date, windows=(7, 14, 21)):
    """Find the nearest row to target_date, expanding window if needed.
    Ties broken by later date. Returns the row (as a Series) or None."""
    for w in windows:
        mask = (df["date"] >= target_date - pd.Timedelta(days=w)) & (
            df["date"] <= target_date + pd.Timedelta(days=w)
        )
        candidates = df[mask]
        if len(candidates) > 0:
            distances = (candidates["date"] - target_date).abs()
            min_dist = distances.min()
            tied = candidates[distances == min_dist]
            return tied.iloc[-1]
    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Find latest non-missing row (d0, v0)
    d0 = None
    v0 = None
    for i in range(len(df) - 1, -1, -1):
        val = df["admissions"].iloc[i]
        if pd.notna(val):
            d0 = df["date"].iloc[i]
            v0 = float(val)
            break

    if d0 is None:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Multi-year seasonal ratio averaging
    ratios = []
    t_1_row = None  # Store T_1 for fallback

    for year_offset in [1, 2]:
        target_y = target_end_date - pd.DateOffset(years=year_offset)
        d0_y = d0 - pd.DateOffset(years=year_offset)

        t_row = find_nearest_row(df, target_y)
        l_row = find_nearest_row(df, d0_y)

        if year_offset == 1:
            t_1_row = t_row

        if (
            t_row is not None
            and pd.notna(t_row["admissions"])
            and l_row is not None
            and pd.notna(l_row["admissions"])
            and float(l_row["admissions"]) > 0
        ):
            T = float(t_row["admissions"])
            L = float(l_row["admissions"])
            r = T / L
            ratios.append(r)

    if len(ratios) >= 1:
        r_avg = float(np.mean(ratios))
        r_avg = max(0.25, min(4.0, r_avg))
        prediction = max(0.0, v0 * r_avg)
    else:
        # Fallback: if T_1 available but L_1 missing, use T_1 directly
        if t_1_row is not None and pd.notna(t_1_row["admissions"]):
            prediction = max(0.0, float(t_1_row["admissions"]))
        elif v0 is not None and np.isfinite(v0):
            prediction = max(0.0, v0)
        else:
            prediction = 0.0

    # Ensure finite nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```
