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
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 532.7142857142857, "summary": "The value at the same calendar week in the previous year captures seasonal timing and magnitude. Expected to be a strong baseline in both lag regimes, especially for long lag where recent data is st | Annual Analogue (Same Calendar Week Last Year) forecaster for weekly NY influenza admissions.\n\nMechanism: The value at the same calendar week in the previous year (target_end_date - 364 days,\npreser"}, {"node_id": "n005", "status": "PASS", "mae": 698.3228605552474, "summary": "For short-lag origins, an exponential weighted average (half-life 4 weeks) of the last 8 weeks captures recent trend better than a single persistence value, reducing noise sensitivity. For long-lag  | Peak-scaled seasonal with EWMA for short-lag origins.\n\nMechanism:\n- Short-lag (lag_days <= 60): Exponential weighted moving average of the last 8 observations\n  with a half-life of 4 weeks (decay = "}, {"node_id": "n012", "status": "PASS", "mae": 335.42857142857144, "summary": "For lag <=60 days, the latest released week and its positive week-over-week change are more predictive than an 8-week EWMA; using last + 0.5*positive change captures seasonal onset while damping noi | Damped recent trend for short lag; unscaled 364-day analogue for long lag.\n\nMechanism:\n- Short-lag (lag_days <= 60): prediction = last_val + 0.5 * max(0, last_val - prev_val).\n  This captures season"}, {"node_id": "n026", "status": "PASS", "mae": 333.8666666666667, "summary": "Using a 3-week trend slope instead of a 1-week difference reduces sensitivity to single-week reporting spikes. Expected to reduce MAE on the 28 short-lag origins where a single anomalous week can in | 3-week damped trend for short-lag; unscaled 364-day analogue for long-lag.\n\nMechanism:\n- Short-lag (lag_days <= 60):\n  - Find val_3_ago as the observation whose date is closest to (last_date - 21 da"}]
```

# Selected parent result

```json
{"mae": 333.8666666666667, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
3-week damped trend for short-lag; unscaled 364-day analogue for long-lag.

Mechanism:
- Short-lag (lag_days <= 60):
  - Find val_3_ago as the observation whose date is closest to (last_date - 21 days).
  - slope = (last_val - val_3_ago) / 3.0
  - prediction = last_val + 0.5 * max(0.0, slope)
  - Fallback: if fewer than 4 rows, use parent's 2-row formula (last + 0.5*max(0, last-prev)).
  - If only 1 row, use that value. If 0 rows, prediction=0.
- Long-lag (lag_days > 60): Find the closest observation to target_end_date - 364 days
  within 28 days. Fallbacks: median in target month of prev year, median of all, then 0.

Deviation from check: The supplied check states val_3_ago=7 (2024-10-26, 14 days before
last), but the stated formula "closest to (last_date - 21 days)" yields 2024-10-19 (value 5).
We implement the stated formula as the intended mechanism.

Control check (per stated formula):
- last_date=2024-11-09, last_val=55, lag_days=14 <= 60, len(df)=111 >= 4
- anchor = 2024-11-09 - 21d = 2024-10-19; closest obs = 2024-10-19 (value 5)
- slope = (55-5)/3 = 16.667
- prediction = 55 + 0.5*16.667 = 63.333
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = df["date"]
    values = df["admissions"].values.astype(float)

    if len(df) == 0:
        forecast = 0.0
    else:
        last_date = dates.iloc[-1]
        last_val = float(values[-1])
        lag_days = (target_end_date - last_date).days

        if lag_days <= 60:
            # SHORT-LAG: 3-week damped trend
            if len(df) >= 4:
                # Find observation closest to (last_date - 21 days)
                anchor = last_date - pd.Timedelta(days=21)
                date_diff = (dates - anchor).abs()
                closest_idx = date_diff.idxmin()
                val_3_ago = float(values[closest_idx])
                slope = (last_val - val_3_ago) / 3.0
                forecast = last_val + 0.5 * max(0.0, slope)
            elif len(df) >= 2:
                # Fallback: parent's 2-row formula
                prev_val = float(values[-2])
                forecast = last_val + 0.5 * max(0.0, last_val - prev_val)
            else:
                forecast = last_val
        else:
            # LONG-LAG: 364-day analogue
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diff = (dates - anchor).abs()

            forecast = None

            # Find closest row within 28 days of anchor
            mask = date_diff <= pd.Timedelta(days=28)
            if mask.any():
                candidates = df[mask].copy()
                candidates["diff"] = (candidates["date"] - anchor).abs()
                closest_idx = candidates["diff"].idxmin()
                forecast = float(df.loc[closest_idx, "admissions"])

            # Fallback: median admissions in target month of previous year
            if forecast is None:
                target_month = target_end_date.month
                prev_year = target_end_date.year - 1
                mask_month = (df["date"].dt.month == target_month) & (
                    df["date"].dt.year == prev_year
                )
                if mask_month.any():
                    forecast = float(df.loc[mask_month, "admissions"].median())

            # Fallback: median of all admissions
            if forecast is None:
                forecast = float(np.median(values))

            # Fallback: 0
            if forecast is None:
                forecast = 0.0

    # Clamp to nonnegative and ensure finite
    forecast = float(forecast)
    if not np.isfinite(forecast):
        forecast = 0.0
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```
