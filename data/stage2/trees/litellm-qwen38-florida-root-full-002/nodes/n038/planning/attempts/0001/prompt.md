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
[{"node_id": "n000", "status": "PASS", "mae": 407.74285714285713, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 738.0714285714286, "summary": "Averaging the target week-of-month across all available years reduces year-to-year noise and gives a more robust seasonal estimate than a single-year analogue. Plausible in both lag regimes when 2+  | Seasonal Climatology (multi-year same-week average) for weekly Florida influenza\nhospital admissions.\n\nMechanism: Determine target month M and week-of-month W from target_end_date\n(W = ceil(day_of_m"}, {"node_id": "n008", "status": "PASS", "mae": 403.2857142857143, "summary": "When the last observation is within 28 days of target_end_date, the most recent value is the strongest predictor of the next week's admissions (the flu season is in a consistent phase). When the gap | Lag-aware hybrid: persistence for short gap, seasonal for long gap.\n\nMechanism:\n- Compute gap = (target_end_date - last_observation_date).days\n- If gap <= 28: use the last observation's admissions v"}, {"node_id": "n018", "status": "PASS", "mae": 491.27755102040817, "summary": "The last observation can be a single-week spike (e.g., 347 following 101 in the short_lag case). An exponentially weighted average of the last 3 observations smooths single-week noise while still re | Lag-aware hybrid with exponentially weighted recent average for short gap.\n\nMechanism:\n- Compute gap = (target_end_date - last_observation_date).days\n- If gap <= 28: use an exponentially weighted av"}, {"node_id": "n038", "status": "PASS", "mae": 403.2857142857143, "summary": "The last observation is the strongest single predictor for the next 1-2 weeks during an active flu season. Smoothing with older values via EWA introduces downward bias when the season is acceleratin | Lag-aware hybrid with pure persistence for short gap.\n\nMechanism:\n- Compute gap = (target_end_date - last_observation_date).days\n- If gap <= 28: use pure persistence — the last observation is the pr"}]
```

# Selected parent result

```json
{"mae": 403.2857142857143, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Lag-aware hybrid with pure persistence for short gap.

Mechanism:
- Compute gap = (target_end_date - last_observation_date).days
- If gap <= 28: use pure persistence — the last observation is the prediction.
  This avoids the downward bias introduced by EWA smoothing when the flu
  season is accelerating (e.g., values jumping from 101 to 347).
- If gap > 28: the series is in a different seasonal phase, so a
  same-period-last-year signal is needed. Find all history rows matching
  (month == target_month) AND (week_of_month == target_wom) where
  week_of_month = ceil(day_of_month / 7). Prediction = mean of matches.
  If no matches, find the observation closest to (target_end_date - 364 days)
  within ±14 days and use its value. If still no match, use overall mean.

Deviation from parent: The short-lag branch (gap <= 28) is changed from
exponentially weighted average of last up to 3 observations to pure
persistence (last observation value). The parent's EWA was found to introduce
downward bias during accelerating flu seasons, costing ~88 MAE points.

Fallback: if history is empty, output 0.0. Ensure prediction is finite and
nonnegative.
"""

import json
import math
import os
import pandas as pd


def week_of_month(day_of_month):
    """Compute week-of-month as ceil(day_of_month / 7)."""
    return math.ceil(day_of_month / 7)


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Fallback: if history is empty, output 0.0
    if df.empty:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Compute gap between last observation and target end date
    last_obs_date = df["date"].iloc[-1]
    gap = (target_end_date - last_obs_date).days

    if gap <= 28:
        # Pure persistence: use the last observation as the forecast
        prediction = float(df["admissions"].iloc[-1])
    else:
        # Seasonal branch: same-period-last-year signal
        M = target_end_date.month
        W = week_of_month(target_end_date.day)

        # Add month and week-of-month columns to history
        df["month"] = df["date"].dt.month
        df["dom"] = df["date"].dt.day
        df["wom"] = df["dom"].apply(week_of_month)

        # Find all rows matching target month and week-of-month
        matches = df[(df["month"] == M) & (df["wom"] == W)]

        if len(matches) > 0:
            prediction = float(matches["admissions"].mean())
        else:
            # Fallback: find observation closest to (target_end_date - 364 days)
            # within ±14 days
            annual_date = target_end_date - pd.Timedelta(days=364)
            candidates = df[
                (df["date"] >= annual_date - pd.Timedelta(days=14))
                & (df["date"] <= annual_date + pd.Timedelta(days=14))
            ]
            if len(candidates) > 0:
                # Pick the closest observation to the annual date
                closest_idx = (candidates["date"] - annual_date).abs().idxmin()
                prediction = float(df.loc[closest_idx, "admissions"])
            else:
                # Further fallback: overall mean of available history
                prediction = float(df["admissions"].mean())

    # Ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = float(df["admissions"].mean())
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"ancestor_id": "n008", "reason": "repeated_predictions"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
