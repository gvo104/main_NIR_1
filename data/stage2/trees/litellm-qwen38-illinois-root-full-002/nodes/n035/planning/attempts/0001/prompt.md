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
[{"node_id": "n000", "status": "PASS", "mae": 275.22857142857146, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 308.63367346938776, "summary": "When recent observations show a clear directional trend (seasonal upswing or decline), a linear fit to the last 6-8 weeks extrapolated to the target date captures the short-term momentum. Best for s | Recent Linear Trend Extrapolation for weekly Illinois influenza hospital admissions.\n\nMechanism:\n- Primary (lag <= 30 days, last_obs > 5): OLS linear fit on last min(8, n) weeks,\n  extrapolated to t"}, {"node_id": "n007", "status": "PASS", "mae": 283.61159249969654, "summary": "Scaling the last observation by the year-over-year ratio (analogue_at_target / analogue_at_last_obs) captures both the current season's level and the expected seasonal change over the forecast windo | Seasonal Ratio Scaling for weekly Illinois influenza hospital admissions.\n\nMechanism:\n- For target_lag_days <= 30 (short lag):\n  - Find analogue_at_target: admissions of the row closest to (target_e"}, {"node_id": "n016", "status": "PASS", "mae": 264.83850204453574, "summary": "The persistence baseline (n000, MAE 275.23) outperforms the pure seasonal ratio (n007, MAE 283.61), indicating the ratio introduces net noise on the 28 short-lag origins. A damped ratio last_obs*(1+ | Damped Seasonal Ratio (Blend with Persistence) for weekly Illinois influenza\nhospital admissions.\n\nMechanism:\n- For target_lag_days <= 30 (short lag):\n  - Find analogue_at_target: admissions of the "}, {"node_id": "n035", "status": "PASS", "mae": 275.7956449016786, "summary": "Averaging annual analogues across all available years at the target calendar position reduces forecast variance on the 7 long-lag origins compared to using a single year's value, which is especially | Multi-Year Seasonal Average for Long Lag + Damped Seasonal Ratio for Short Lag.\n\nMechanism:\n- For target_lag_days <= 30 (short lag):\n  - Same as parent: damped seasonal ratio with 0.5 damping factor"}]
```

# Selected parent result

```json
{"mae": 275.7956449016786, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Multi-Year Seasonal Average for Long Lag + Damped Seasonal Ratio for Short Lag.

Mechanism:
- For target_lag_days <= 30 (short lag):
  - Same as parent: damped seasonal ratio with 0.5 damping factor.
  - Find analogue_at_target (closest to target_end_date - 365)
  - Find analogue_at_last (closest to last_date - 365)
  - If analogue_at_last > 5: prediction = last_obs * (1.0 + 0.5 * (ratio - 1.0))
  - Else: prediction = last_obs (persistence fallback)

- For target_lag_days > 30 (long lag):
  - For offset in [1, 2, 3]: compute analogue_date = target_end_date - offset*365 days
  - Find the observation closest to analogue_date; if within 14 days, record its value
  - If at least one value found: prediction = mean of found values
  - If none found: prediction = last_obs (persistence fallback)

- Clamp to max(0, prediction); if not finite, set 0.

Deviation from instructions: Added a 14-day proximity threshold for "found" to avoid
matching observations that are hundreds of days away (e.g., when the target analogue
date falls before the start of available history). This ensures only genuinely
seasonal analogues are used.

Check trace (target_end_date=2024-11-16, last_date=2024-04-27, last_obs=86, lag=203):
  Long lag branch (203 > 30):
  offset=1: analogue_date = 2023-11-16, closest row 2023-11-18 (2 days) -> 72
  offset=2: analogue_date = 2022-11-16, closest row ~2022-11-12 or 2022-11-19 -> value
  offset=3: analogue_date = 2021-11-16, closest row 2022-10-01 (~320 days) -> NOT found
  Prediction = mean of [72, 2022-Nov-value]
"""

import json
import os

import numpy as np
import pandas as pd

MAX_ANALOGUE_DISTANCE_DAYS = 14


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])

    target_lag_days = (target_end_date - last_date).days

    def find_analogue(target_date, max_distance_days=None):
        """Return the admission value of the observation closest to target_date.
        If max_distance_days is specified, return None if closest is farther than that.
        Returns None if df is empty."""
        if len(df) == 0:
            return None
        date_diffs = (df["date"] - target_date).abs()
        idx = date_diffs.idxmin()
        min_distance = date_diffs.loc[idx]
        if max_distance_days is not None and min_distance > pd.Timedelta(
            days=max_distance_days
        ):
            return None
        return float(df["admissions"].iloc[idx])

    if target_lag_days <= 30:
        # Short lag: damped seasonal ratio (same as parent)
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_last_date = last_date - pd.Timedelta(days=365)

        analogue_at_target = find_analogue(analogue_target_date)
        analogue_at_last = find_analogue(analogue_last_date)

        if analogue_at_target is None or analogue_at_last is None:
            prediction = last_obs
        elif analogue_at_last > 5:
            ratio = analogue_at_target / analogue_at_last
            prediction = last_obs * (1.0 + 0.5 * (ratio - 1.0))
        else:
            prediction = last_obs
    else:
        # Long lag (> 30 days): multi-year seasonal average
        values = []
        for offset in [1, 2, 3]:
            analogue_date = target_end_date - pd.Timedelta(days=offset * 365)
            val = find_analogue(
                analogue_date, max_distance_days=MAX_ANALOGUE_DISTANCE_DAYS
            )
            if val is not None:
                values.append(val)

        if values:
            prediction = float(np.mean(values))
        else:
            prediction = last_obs

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
