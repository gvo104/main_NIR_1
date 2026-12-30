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
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 538.3956462585035, "summary": "In short_lag, admissions may have momentum; a least-squares trend over the last 6 weeks extrapolated to target_end captures acceleration or decay. | Recent 6-week linear trend forecast for weekly Texas influenza hospital admissions.\n\nMechanism: Fit a least-squares linear trend (y = a + b*t) to the last 6 weekly\nobservations, then extrapolate to "}, {"node_id": "n006", "status": "PASS", "mae": 470.77142857142854, "summary": "For short-lag origins (target 14 days ahead), the prior-year same-week value captures the seasonal level more reliably than a 6-week linear trend extrapolation. Influenza peaks are driven by recurri | Seasonal naive forecast (prior-year same-week) for weekly Texas influenza hospital admissions.\n\nMechanism: Compute the prior-year target date (target_end_date - 365 days).\nFind the observation in hi"}, {"node_id": "n014", "status": "PASS", "mae": 428.88331586239445, "summary": "Scaling the prior-year target value by the ratio of recent weeks' mean to their prior-year equivalents captures season-to-season level shifts. When the current season is running above or below last  | Smoothed seasonal ratio forecast for weekly Texas influenza hospital admissions.\n\nMechanism:\n1. Compute the prior-year target date (target_end_date - 365 days) and find the\n   closest observation wi"}, {"node_id": "n031", "status": "EXECUTION_ERROR", "mae": null, "summary": "For the 7 origins with 161-203-day lags, the parent uses only the prior-year target and discards the latest available spring level. Scaling the prior-year target by a clipped median ratio from the l | Long-lag season-scale seasonal forecast for weekly Texas influenza hospital admissions.\n\nMechanism:\n1. Read task.json and history.csv; parse dates, sort, keep date <= issue_date.\n2. If n=0, write 0."}]
```

# Selected parent result

```json
{"mae": null, "status": "ERROR", "successful_weeks": 0, "total_weeks": 35, "error_category": "execution", "error_messages": ["Traceback (most recent call last):\n  File \"/workspace/.stage0-a9921144f0a44e85b9ac06dbd6e05aeb.py\", line 142, in <module>\n    main()\n  File \"/workspace/.stage0-a9921144f0a44e85b9ac06dbd6e05aeb.py\", line 56, in main\n    min_diff_days = int(date_diffs.values[min_idx].days)\n                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\nAttributeError: 'numpy.timedelta64' object has no attribute 'days'\n\nContainer exited with status 1.", "Traceback (most recent call last):\n  File \"/workspace/.stage0-e318ae72d05b48c9b71fc1e340028fa0.py\", line 142, in <module>\n    main()\n  File \"/workspace/.stage0-e318ae72d05b48c9b71fc1e340028fa0.py\", line 56, in main\n    min_diff_days = int(date_diffs.values[min_idx].days)\n                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\nAttributeError: 'numpy.timedelta64' object has no attribute 'days'\n\nContainer exited with status 1.", "Traceback (most recent call last):\n  File \"/workspace/.stage0-28de868b49854f11ab9cf64184e5d714.py\", line 142, in <module>\n    main()\n  File \"/workspace/.stage0-28de868b49854f11ab9cf64184e5d714.py\", line 56, in main\n    min_diff_days = int(date_diffs.values[min_idx].days)\n                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\nAttributeError: 'numpy.timedelta64' object has no attribute 'days'\n\nContainer exited with status 1."]}
```

# Selected parent source

```python
"""
Long-lag season-scale seasonal forecast for weekly Texas influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv; parse dates, sort, keep date <= issue_date.
2. If n=0, write 0.
3. Compute S: observation closest to (target_end_date - 365 days) within 14 days;
   tie-break earlier date (naturally handled by sorted order + argmin).
   If none within 14 days, S = median of last min(12, n) values.
4. Short-lag (lag_days <= 42): parent logic preserved exactly - last min(4,n) rows,
   mean current / mean matched prior-year values; if >= 2 pairs and R in [0.1,10],
   prediction = S*R, else S.
5. Long-lag (lag_days > 42): take last min(12,n) rows; for each (d,v), find closest
   d-365 within 14 days; if p>0 add r=v/p. If >= 4 valid ratios, R = median(r)
   clipped to [0.25, 4], prediction = S*R; otherwise prediction = S.
6. Clamp to finite nonnegative.

Improvement over parent: The parent uses plain seasonal naive (S) for all long-lag
cases, discarding the latest spring level. This version scales S by a clipped median
ratio from the last 12 available weeks to their prior-year equivalents, capturing
persistent season-intensity shifts expected to reduce long-lag MAE.
"""

import json
import math
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to observations available by issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Compute S: observation closest to (target_end_date - 365 days)
        prior_year_target = target_end_date - pd.Timedelta(days=365)
        date_diffs = (df["date"] - prior_year_target).abs()
        min_idx = int(np.argmin(date_diffs.values))
        min_diff_days = int(date_diffs.values[min_idx].days)

        if min_diff_days <= 14:
            S = float(df["admissions"].iloc[min_idx])
        else:
            # Fallback: median of last min(12, n) observations
            k = min(12, n)
            S = float(df["admissions"].iloc[-k:].median())

        # Compute lag_days
        last_obs_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 42:
            # Short-lag branch: parent logic preserved
            k = min(4, n)
            recent = df.iloc[-k:]

            current_values = []
            prior_year_values = []

            for i in range(len(recent)):
                obs_date = recent["date"].iloc[i]
                obs_value = float(recent["admissions"].iloc[i])
                current_values.append(obs_value)

                py_date = obs_date - pd.Timedelta(days=365)
                diffs = (df["date"] - py_date).abs()
                idx = int(np.argmin(diffs.values))
                diff_days = int(diffs.values[idx].days)

                if diff_days <= 14:
                    prior_year_values.append(float(df["admissions"].iloc[idx]))

            if len(prior_year_values) >= 2:
                mean_current = sum(current_values) / len(current_values)
                mean_prior = sum(prior_year_values) / len(prior_year_values)

                if mean_prior > 0:
                    R = mean_current / mean_prior
                    if math.isfinite(R) and 0.1 <= R <= 10.0:
                        prediction = S * R
                    else:
                        prediction = S
                else:
                    prediction = S
            else:
                prediction = S
        else:
            # Long-lag branch: season-scale
            k = min(12, n)
            recent = df.iloc[-k:]

            ratios = []
            for i in range(len(recent)):
                obs_date = recent["date"].iloc[i]
                obs_value = float(recent["admissions"].iloc[i])

                py_date = obs_date - pd.Timedelta(days=365)
                diffs = (df["date"] - py_date).abs()
                idx = int(np.argmin(diffs.values))
                diff_days = int(diffs.values[idx].days)

                if diff_days <= 14:
                    p_val = float(df["admissions"].iloc[idx])
                    if p_val > 0:
                        ratios.append(obs_value / p_val)

            if len(ratios) >= 4:
                R = float(np.median(ratios))
                R = max(0.25, min(4.0, R))
                prediction = S * R
            else:
                prediction = S

    # Final safety: ensure finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
