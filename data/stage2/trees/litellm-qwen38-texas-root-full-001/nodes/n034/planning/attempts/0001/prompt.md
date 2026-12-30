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
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 470.77142857142854, "summary": "Primary signal is annual seasonality. When target_end_date has a published value exactly 52 weeks earlier, that value estimates the target, especially in long_lag where current-season data are missi | 52-Week Calendar Analogue for weekly Texas influenza hospital admissions.\n\nMechanism: The primary signal is annual seasonality. Compute d0 = target_end_date - 364 days.\nIf a history row exists at ex"}, {"node_id": "n007", "status": "PASS", "mae": 739.0285714285715, "summary": "Averaging the 52-week analogue with the 104-week analogue (when available) reduces the variance of the seasonal estimate by smoothing over year-to-year intensity fluctuations. This should help on lo | Multi-Season Analogue Average for weekly Texas influenza hospital admissions.\n\nMechanism: The primary signal is annual seasonality. We compute two analogue dates:\n- d0 = target_end_date - 364 days ("}, {"node_id": "n016", "status": "PASS", "mae": 470.77142857142854, "summary": "The single 52-week seasonal analogue with a 14-day matching tolerance is the dominant predictor for this series. The parent's regression from 470.77 to 739.03 came from tightening tolerance to 7 day | 52-Week Analogue with 14-Day Tolerance for weekly Texas influenza hospital admissions.\n\nMechanism: The dominant predictor is the single 52-week seasonal analogue.\nWe compute d0 = target_end_date - 3"}, {"node_id": "n034", "status": "EXECUTION_ERROR", "mae": null, "summary": "The parent uses only the prior-year target analogue, ignoring the latest observed level. Scaling that analogue by the latest current/prior-year same-week ratio imports the current season's intensity | Year-to-Year Seasonal Ratio Scaling for weekly Texas influenza hospital admissions.\n\nMechanism: Uses the 52-week seasonal analogue (b) scaled by the current/prior-year\nratio computed from the latest"}]
```

# Selected parent result

```json
{"mae": null, "status": "ERROR", "successful_weeks": 0, "total_weeks": 35, "error_category": "execution", "error_messages": ["Traceback (most recent call last):\n  File \"/workspace/.stage0-1fdf48e091934a6bb8fbc7d7cb657a11.py\", line 103, in <module>\n    main()\n  File \"/workspace/.stage0-1fdf48e091934a6bb8fbc7d7cb657a11.py\", line 75, in main\n    b = find_nearest_value(df, d0, tolerance_days=14)\n        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/workspace/.stage0-1fdf48e091934a6bb8fbc7d7cb657a11.py\", line 46, in find_nearest_value\n    closest = df.loc[date_diff[mask] == min_diff]\n              ~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py\", line 1153, in __getitem__\n    return self._getitem_axis(maybe_callable, axis=axis)\n           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py\", line 1375, in _getitem_axis\n    return self._getbool_axis(key, axis=axis)\n           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py\", line 1171, in _getbool_axis\n    key = check_bool_indexer(labels, key)\n          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py\", line 2575, in check_bool_indexer\n    raise IndexingError(\npandas.errors.IndexingError: Unalignable boolean Series provided as indexer (index of the boolean Series and of the indexed object do not match).\n\nContainer exited with status 1.", "Traceback (most recent call last):\n  File \"/workspace/.stage0-a33fb31dfebc40539f48e78ed8edd1cb.py\", line 103, in <module>\n    main()\n  File \"/workspace/.stage0-a33fb31dfebc40539f48e78ed8edd1cb.py\", line 75, in main\n    b = find_nearest_value(df, d0, tolerance_days=14)\n        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/workspace/.stage0-a33fb31dfebc40539f48e78ed8edd1cb.py\", line 46, in find_nearest_value\n    closest = df.loc[date_diff[mask] == min_diff]\n              ~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py\", line 1153, in __getitem__\n    return self._getitem_axis(maybe_callable, axis=axis)\n           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py\", line 1375, in _getitem_axis\n    return self._getbool_axis(key, axis=axis)\n           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py\", line 1171, in _getbool_axis\n    key = check_bool_indexer(labels, key)\n          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py\", line 2575, in check_bool_indexer\n    raise IndexingError(\npandas.errors.IndexingError: Unalignable boolean Series provided as indexer (index of the boolean Series and of the indexed object do not match).\n\nContainer exited with status 1.", "Traceback (most recent call last):\n  File \"/workspace/.stage0-f801e6e65e33455eb10408bbc2186905.py\", line 103, in <module>\n    main()\n  File \"/workspace/.stage0-f801e6e65e33455eb10408bbc2186905.py\", line 75, in main\n    b = find_nearest_value(df, d0, tolerance_days=14)\n        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/workspace/.stage0-f801e6e65e33455eb10408bbc2186905.py\", line 46, in find_nearest_value\n    closest = df.loc[date_diff[mask] == min_diff]\n              ~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py\", line 1153, in __getitem__\n    return self._getitem_axis(maybe_callable, axis=axis)\n           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py\", line 1375, in _getitem_axis\n    return self._getbool_axis(key, axis=axis)\n           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py\", line 1171, in _getbool_axis\n    key = check_bool_indexer(labels, key)\n          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py\", line 2575, in check_bool_indexer\n    raise IndexingError(\npandas.errors.IndexingError: Unalignable boolean Series provided as indexer (index of the boolean Series and of the indexed object do not match).\n\nContainer exited with status 1."]}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Year-to-Year Seasonal Ratio Scaling for weekly Texas influenza hospital admissions.

Mechanism: Uses the 52-week seasonal analogue (b) scaled by the current/prior-year
ratio computed from the latest observation. Specifically:
- b = admissions value nearest to (target_end_date - 364 days) within 14 days
- a = admissions value nearest to (d_last - 364 days) within 14 days, where d_last
  is the most recent observation date
- ratio = x_last / a, bounded to [0.25, 4.0]
- prediction = max(0, b * ratio)

Fallbacks:
- If a is missing or zero: predict b (if available)
- If b is missing: predict mean of last 4 observations (or fewer)
- If history is empty: predict 0

Applicability: Best when the history contains both a prior-year target analogue
and a prior-year value near the latest observation. This imports the current
season's intensity relative to the prior year, improving forecasts when seasons
differ in level.

Material deviation: None. Implements the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_nearest_value(df, target_date, tolerance_days=14):
    """Find the admissions value at target_date or nearest within tolerance_days.

    If tied, use the earliest date.
    Returns the float value if found, None otherwise.
    """
    date_diff = (df["date"] - pd.Timestamp(target_date)).dt.days.abs()
    mask = date_diff <= tolerance_days
    if not mask.any():
        return None

    min_diff = date_diff[mask].min()
    closest = df.loc[date_diff[mask] == min_diff]
    # If tied, use earliest date
    closest = closest.sort_values("date")
    return float(closest.iloc[0]["admissions"])


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Defensive filter: only use rows on or before issue_date
    df = df[df["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        d_last = df.iloc[-1]["date"]
        x_last = float(df.iloc[-1]["admissions"])

        # Compute b: nearest to target_end_date - 364 days
        d0 = target_end_date - timedelta(days=364)
        b = find_nearest_value(df, d0, tolerance_days=14)

        # Compute a: nearest to d_last - 364 days
        d_a = d_last - timedelta(days=364)
        a = find_nearest_value(df, d_a, tolerance_days=14)

        if a is not None and a > 0 and b is not None:
            ratio = x_last / a
            ratio = max(0.25, min(4.0, ratio))
            prediction = max(0.0, b * ratio)
        elif b is not None:
            prediction = b
        else:
            # Fallback: mean of last 4 observations
            last_n = min(4, len(df))
            prediction = float(df["admissions"].tail(last_n).mean())

    # Ensure prediction is finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
