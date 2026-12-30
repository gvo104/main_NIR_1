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
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 568.3428571428572, "summary": "Primary signal is recent slope/momentum. If the last two published weeks define a stable weekly change, extrapolate by calendar weeks to target; plausible in short_lag during rapid autumn upturns, l | Two-Point Linear Trend forecast for weekly Texas influenza hospital admissions.\n\nMechanism: Uses the last two published weekly observations to compute a linear\nslope, then extrapolates to target_end"}, {"node_id": "n008", "status": "PASS", "mae": 470.77142857142854, "summary": "The value from exactly 52 weeks before target_end_date captures the seasonal level of influenza admissions. For long-lag origins (161-203 days), the parent's linear trend extrapolates a spring decli | Seasonal Naive (52-week lookup) forecast for weekly Texas influenza hospital admissions.\n\nMechanism:\n  1. Compute target_last_year = target_end_date - 364 days (exactly 52 weeks, same day-of-week).\n"}, {"node_id": "n019", "status": "PASS", "mae": 399.42857142857144, "summary": "Adding the year-over-year absolute difference (target_last_year - recent_last_year) to the last observed value captures seasonal shape additively. Unlike the multiplicative ratio, this is more stabl | Additive Seasonal Offset forecast for weekly Texas influenza hospital admissions.\n\nMechanism:\n  1. Read task.json to get target_end_date. Read history.csv, sort by date.\n  2. Compute target_last_yea"}, {"node_id": "n040", "status": "PASS", "mae": 418.3272727272727, "summary": "For long-lag origins (161-203 days), the current flu season's overall level may differ from last year. Scaling the seasonal naive prediction by the year-over-year ratio at the last observation point | Season-ratio scaled seasonal naive for weekly Texas influenza hospital admissions.\n\nMechanism:\n  1. Read task.json for target_end_date; read history.csv, sort by date.\n  2. Compute target_last_year "}]
```

# Selected parent result

```json
{"mae": 418.3272727272727, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Season-ratio scaled seasonal naive for weekly Texas influenza hospital admissions.

Mechanism:
  1. Read task.json for target_end_date; read history.csv, sort by date.
  2. Compute target_last_year = target_end_date - 364 days (exactly 52 weeks).
     Find seasonal_target via exact or ±7-day match in history.
  3. Compute recent_last_year = last_observed_date - 364 days.
     Find seasonal_recent via exact or ±7-day match in history.
  4. Compute target_lag_days = (target_end_date - last_observed_date).days.
  5. If target_lag_days <= 42 AND seasonal_recent is not None AND seasonal_target is not None:
       forecast = last_obs + (seasonal_target - seasonal_recent)  [additive offset]
  6. Elif target_lag_days > 42 AND seasonal_target is not None AND seasonal_recent is not None
     AND seasonal_recent > 0:
       ratio = last_obs / seasonal_recent, clamped to [0.2, 5.0]
       forecast = seasonal_target * ratio  [ratio-scaled seasonal naive]
  7. Elif seasonal_target is not None: forecast = seasonal_target.
  8. Else: forecast = last_obs.
  9. If history empty, forecast = 0.
  10. Clamp to max(0, forecast), ensure finite.

Rationale:
  The parent (additive seasonal offset, MAE 399.43) uses additive offset for short
  lags (≤42 days) and pure seasonal naive for long lags (>42 days). For long-lag
  origins (7 of 35), the last observed value may indicate a different seasonal level
  than last year. The ratio scaling captures this: if the current season is running
  higher (or lower) than last year at the same calendar point, we scale the seasonal
  target accordingly. The ratio is clamped to [0.2, 5.0] to prevent extreme scaling
  when seasonal_recent is very small.

Control input trace:
  target_end_date = 2024-11-16
  last_observed_date = 2024-04-27, last_observed_value = 150
  target_lag_days = (2024-11-16 - 2024-04-27).days = 203
  target_last_year = 2024-11-16 - 364 days = 2023-11-18 → seasonal_target = 373
  recent_last_year = 2024-04-27 - 364 days = 2023-04-29 → seasonal_recent = 110
  Since 203 > 42 and seasonal_recent = 110 > 0:
    ratio = 150 / 110 ≈ 1.3636 (within [0.2, 5.0])
    forecast = 373 * 1.3636 ≈ 508.6
"""

import json
import math
import os

import pandas as pd


def find_closest_value(df, target_date, max_days=7):
    """Find the admissions value for target_date (exact match or closest within ±max_days).

    Returns None if no row is within the tolerance.
    """
    # Exact match
    mask_exact = df["date"] == target_date
    if mask_exact.any():
        return float(df.loc[mask_exact, "admissions"].iloc[0])

    # Closest within ±max_days
    diff = (df["date"] - target_date).abs()
    mask_close = diff <= pd.Timedelta(days=max_days)
    if mask_close.any():
        idx_close = diff[mask_close].idxmin()
        return float(df.loc[idx_close, "admissions"])

    return None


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
        last_observed_date = df.iloc[-1]["date"]
        last_observed_value = float(df.iloc[-1]["admissions"])

        # Step 2: Compute target_last_year = target_end_date - 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)
        seasonal_target = find_closest_value(df, target_last_year)

        # Step 3: Compute recent_last_year = last_observed_date - 364 days
        recent_last_year = last_observed_date - pd.Timedelta(days=364)
        seasonal_recent = find_closest_value(df, recent_last_year)

        # Step 4: Compute target_lag_days
        target_lag_days = (target_end_date - last_observed_date).days

        # Steps 5-8: Main logic
        if (
            target_lag_days <= 42
            and seasonal_recent is not None
            and seasonal_target is not None
        ):
            # Additive seasonal offset: adjust last observed by last year's seasonal change
            prediction = last_observed_value + (seasonal_target - seasonal_recent)
        elif (
            target_lag_days > 42
            and seasonal_target is not None
            and seasonal_recent is not None
            and seasonal_recent > 0
        ):
            # Ratio-scaled seasonal naive for long lags
            ratio = last_observed_value / seasonal_recent
            ratio = max(0.2, min(5.0, ratio))
            prediction = seasonal_target * ratio
        elif seasonal_target is not None:
            # Seasonal naive fallback
            prediction = seasonal_target
        else:
            # Last resort: use last observed value
            prediction = last_observed_value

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
