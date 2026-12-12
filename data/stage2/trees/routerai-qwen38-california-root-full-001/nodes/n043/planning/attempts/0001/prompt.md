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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 541.1142857142858, "summary": "Primary signal is the short-term slope from the last three observations. Expected effect: adds a small positive momentum adjustment for short_lag when the recent path is upward. Plausible for short_ | Recent 3-week OLS trend for one-week-ahead forecasting of weekly CA flu admissions.\n\nMechanism:\n- If lag_days <= 28 and n >= 3: fit OLS on last 3 observations (x=0,1,2),\n  forecast at x = 2 + lag_da"}, {"node_id": "n009", "status": "PASS", "mae": 782.2585857849309, "summary": "The raw prior-year same-week value assumes the current season has the same overall intensity as the prior year. Scaling it by the ratio of current overall median to prior-year overall median account | Level-adjusted seasonal index for one-week-ahead forecasting of weekly CA flu admissions.\n\nMechanism:\n- If lag_days > 28 (long-lag / seasonal gap):\n  1. Compute prior_target_date = target_end_date -"}, {"node_id": "n020", "status": "PASS", "mae": 517.2800143563595, "summary": "For the 28 origins with target_lag_days=14, the last published week is closest to target_end_date and should dominate a one-week-ahead point forecast. Replacing the parent's mean of the last four we | Short-lag latest-week persistence for one-week-ahead forecasting of weekly CA flu admissions.\n\nMechanism:\n- If lag_days <= 28 (short-lag / recent data):\n  Use the admissions value of the last observ"}, {"node_id": "n043", "status": "PASS", "mae": 517.5374862780078, "summary": "A single prior-year observation is a noisy estimate of the seasonal level at the target week. Replacing it with the median of all prior-year observations within ±21 days of the prior target date red | Long-lag multi-week seasonal median for one-week-ahead forecasting of weekly CA flu admissions.\n\nMechanism:\n- If lag_days <= 28 (short-lag / recent data):\n  Use the admissions value of the last obse"}]
```

# Selected parent result

```json
{"mae": 517.5374862780078, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Long-lag multi-week seasonal median for one-week-ahead forecasting of weekly CA flu admissions.

Mechanism:
- If lag_days <= 28 (short-lag / recent data):
  Use the admissions value of the last observation (persistence).

- If lag_days > 28 (long-lag / seasonal gap):
  1. Compute prior_target_date = target_end_date - 364 days.
  2. Define a ±21-day window around prior_target_date.
  3. Select all history observations with dates in this window.
     - If count >= 2: py_anchor = median of those observations.
     - If count == 1: py_anchor = that single value.
     - If count == 0: fallback to current_median (median of all history admissions).
  4. Define a ±182-day window around prior_target_date for level scaling.
  5. Compute py_median = median of observations in the ±182d window.
  6. Compute current_median = median of all observations in history.
  7. If py_anchor > 0 and py_median > 0 and window_len >= 4:
       prediction = py_anchor * (current_median / py_median)
     Else:
       prediction = py_anchor
  8. Fallback if py_anchor is 0 or unavailable: prediction = current_median.

Deviation from parent:
  The parent used a single closest prior-year observation as the seasonal anchor.
  This version replaces it with the median of all observations within ±21 days of
  the prior target date, reducing variance in the seasonal anchor on long-lag origins
  where a single prior-year week may be an outlier.

Control check trace (target_end_date=2024-11-16, last_obs=2024-04-27, lag_days=203):
  - lag_days=203 > 28, so long-lag branch is taken.
  - prior_target_date = 2024-11-16 - 364d = 2023-11-18.
  - ±21d window: [2023-10-28, 2023-12-09].
  - Multiple weekly observations fall in this window (including 2023-11-18 with 360).
  - py_anchor = median of those observations (differs from parent's single 360).
  - ±182d window for py_median is computed.
  - prediction = py_anchor * (current_median / py_median), a finite nonnegative value.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    # If history is empty, write prediction 0
    if n == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_obs_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    # Overall median (ultimate fallback)
    current_median = float(df["admissions"].median())

    if lag_days <= 28:
        # --- Short-lag branch: latest-week persistence ---
        last_val = float(df["admissions"].iloc[-1])
        if not np.isfinite(last_val) or last_val < 0:
            prediction = 0.0
        else:
            prediction = last_val
    else:
        # --- Long-lag branch: multi-week seasonal median with level adjustment ---
        prior_target_date = target_end_date - timedelta(days=364)
        prior_target_ts = pd.Timestamp(prior_target_date)

        # Step 2-3: ±21-day window around prior_target_date for py_anchor
        anchor_window_start = prior_target_ts - pd.Timedelta(days=21)
        anchor_window_end = prior_target_ts + pd.Timedelta(days=21)

        anchor_mask = (df["date"] >= anchor_window_start) & (
            df["date"] <= anchor_window_end
        )
        anchor_obs = df.loc[anchor_mask, "admissions"]
        anchor_count = len(anchor_obs)

        if anchor_count >= 2:
            py_anchor = float(anchor_obs.median())
        elif anchor_count == 1:
            py_anchor = float(anchor_obs.iloc[0])
        else:
            # No observations in the ±21d window; fallback
            py_anchor = current_median

        # Step 4-5: ±182-day window around prior_target_date for py_median
        level_window_start = prior_target_ts - pd.Timedelta(days=182)
        level_window_end = prior_target_ts + pd.Timedelta(days=182)

        level_mask = (df["date"] >= level_window_start) & (
            df["date"] <= level_window_end
        )
        level_obs = df.loc[level_mask, "admissions"]
        window_len = len(level_obs)

        # Step 6-7: Apply level scaling if conditions are met
        if py_anchor > 0 and window_len >= 4:
            py_median = float(level_obs.median())
            if py_median > 0:
                level_ratio = current_median / py_median
                prediction = py_anchor * level_ratio
            else:
                prediction = py_anchor
        else:
            # Fallback if py_anchor is 0 or window too small
            prediction = py_anchor if py_anchor > 0 else current_median

    # Clamp to nonnegative and ensure finite
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
