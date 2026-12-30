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
[{"node_id": "n000", "status": "PASS", "mae": 275.22857142857146, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 450.6, "summary": "A seasonal exponential smoothing model with 52-week period captures both the level and the annual shape, adapting to year-over-year amplitude changes. It uses all available history and naturally han | Holt-Winters Additive Seasonal (period=52) for weekly Illinois influenza hospital admissions.\n\nMechanism: Fits an additive Holt-Winters model with 52-week seasonality to capture\nboth the annual seas"}, {"node_id": "n008", "status": "PASS", "mae": 265.0857142857143, "summary": "The 28 short-lag (14-day) origins dominate the MAE. For these, the last observation captures recent momentum better than a poorly-estimated 52-week seasonal curve (only 1.6–2.6 years of data). For t | Lag-aware routing: persistence for short-lag, annual analogue for long-lag.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_obs_date).days\n- If lag_days <= 30: use persistence (last observa"}, {"node_id": "n019", "status": "EXECUTION_ERROR", "mae": null, "summary": "A single annual analogue point is noisy and may fall on a rising or falling edge of the seasonal curve. Averaging all observations within ±14 days of (target_end_date - 365) reduces variance and bet | Windowed annual analogue for long-lag, persistence for short-lag.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_obs_date).days\n- If lag_days <= 30: use persistence (last observation value"}]
```

# Selected parent result

```json
{"mae": null, "status": "ERROR", "successful_weeks": 28, "total_weeks": 35, "error_category": "execution", "error_messages": ["Traceback (most recent call last):\n  File \"/workspace/.stage0-32bae16fb70b42d48f0732c02e1fd32b.py\", line 86, in <module>\n    main()\n  File \"/workspace/.stage0-32bae16fb70b42d48f0732c02e1fd32b.py\", line 58, in main\n    window_mask = (series.index - analogue_target).abs() <= pd.Timedelta(\n                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\nAttributeError: 'TimedeltaIndex' object has no attribute 'abs'\n\nContainer exited with status 1.", "Traceback (most recent call last):\n  File \"/workspace/.stage0-639c453085ba413290af8d84fdbcc8e3.py\", line 86, in <module>\n    main()\n  File \"/workspace/.stage0-639c453085ba413290af8d84fdbcc8e3.py\", line 58, in main\n    window_mask = (series.index - analogue_target).abs() <= pd.Timedelta(\n                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\nAttributeError: 'TimedeltaIndex' object has no attribute 'abs'\n\nContainer exited with status 1.", "Traceback (most recent call last):\n  File \"/workspace/.stage0-7fa9e1c6f4914c7f8baa2189e2794453.py\", line 86, in <module>\n    main()\n  File \"/workspace/.stage0-7fa9e1c6f4914c7f8baa2189e2794453.py\", line 58, in main\n    window_mask = (series.index - analogue_target).abs() <= pd.Timedelta(\n                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\nAttributeError: 'TimedeltaIndex' object has no attribute 'abs'\n\nContainer exited with status 1."]}
```

# Selected parent source

```python
"""
Windowed annual analogue for long-lag, persistence for short-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 30: use persistence (last observation value) since recent momentum
  is the best signal when we're close to the target date.
- If lag_days > 30: use a windowed annual analogue:
  (a) Compute analogue_target = target_end_date - 365 days.
  (b) Find all observations within ±14 days of analogue_target.
  (c) If at least one observation exists in the window, prediction = mean of those values.
  (d) If no observations in the window, fall back to the single nearest observation
      to analogue_target (parent behavior).
  (e) If history is empty: prediction = 0.

Rationale: A single annual analogue point is noisy and may fall on a rising or falling
edge of the seasonal curve. Averaging all observations within ±14 days of (target_end_date - 365)
reduces variance and better represents the true seasonal level at that time of year,
especially when the season is in transition.

Deviations from plan: None.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Load task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Load history
    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    series = df.set_index("date")["admissions"].astype(float)

    # Fallback: empty series
    if len(series) == 0:
        prediction = 0.0
    else:
        last_obs_date = series.index[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 30:
            # Short-lag: persistence (last observation captures recent momentum)
            prediction = float(series.iloc[-1])
        else:
            # Long-lag: windowed annual analogue
            analogue_target = target_end_date - pd.Timedelta(days=365)

            # Find all observations within ±14 days of analogue_target
            window_mask = (series.index - analogue_target).abs() <= pd.Timedelta(
                days=14
            )
            window_values = series[window_mask]

            if len(window_values) >= 1:
                # Mean of all observations in the window
                prediction = float(window_values.mean())
            else:
                # Fallback: single nearest observation to analogue_target
                idx = series.index.get_indexer([analogue_target], method="nearest")[0]
                if idx >= 0:
                    prediction = float(series.iloc[idx])
                else:
                    prediction = 0.0

    # Ensure nonnegative and finite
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
