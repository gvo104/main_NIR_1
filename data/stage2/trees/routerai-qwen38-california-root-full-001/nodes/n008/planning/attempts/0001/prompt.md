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
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 541.1142857142858, "summary": "Primary signal is the short-term slope from the last three observations. Expected effect: adds a small positive momentum adjustment for short_lag when the recent path is upward. Plausible for short_ | Recent 3-week OLS trend for one-week-ahead forecasting of weekly CA flu admissions.\n\nMechanism:\n- If lag_days <= 28 and n >= 3: fit OLS on last 3 observations (x=0,1,2),\n  forecast at x = 2 + lag_da"}, {"node_id": "n008", "status": "PASS", "mae": 589.2107832167442, "summary": "The prior-year same-week value encodes the seasonal position in the flu epidemic curve, a stronger signal than a 3-point OLS slope for short-lag. Replacing slope extrapolation with a seasonal-ratio  | Seasonal-ratio short-lag forecast for weekly CA flu admissions.\n\nMechanism:\n- If lag_days <= 28 (short-lag regime):\n  (a) Compute prior_target_date = target_end_date - 364 days.\n  (b) Find the obser"}]
```

# Selected parent result

```json
{"mae": 589.2107832167442, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Seasonal-ratio short-lag forecast for weekly CA flu admissions.

Mechanism:
- If lag_days <= 28 (short-lag regime):
  (a) Compute prior_target_date = target_end_date - 364 days.
  (b) Find the observation closest to prior_target_date; if it is more than
      14 days away, fall back to current_recent_mean.
  (c) current_recent_mean = mean of the last min(4, n) observations.
  (d) Find the observation closest to (prior_target_date - 28 days); call its
      date the anchor. Compute py_recent_mean as the mean of all observations
      within ±14 days of that anchor date.
  (e) If py_target > 0 and py_recent_mean > 0:
         seasonal_ratio = py_target / py_recent_mean
         prediction = current_recent_mean * seasonal_ratio
      Otherwise fall back to current_recent_mean.
- If lag_days > 28 (long-lag / seasonal gap):
  Use the observation closest to (target_end_date - 364 days).
  Fallback: overall median.

Applicability: Designed to improve on OLS slope extrapolation in the short-lag
regime by anchoring the forecast to the prior-year epidemic shape. The seasonal
ratio captures whether the flu season is ramping up, peaking, or declining,
which a 3-point linear trend cannot distinguish from noise.

Deviation note: The ±14-day window for py_recent_mean is centered on the actual
observation date closest to (prior_target_date - 28 days), not on the computed
date itself. This guarantees at least one observation in the window.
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

    if n == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # --- Short-lag: seasonal-ratio approach ---

            # (a) prior_target_date
            prior_target_date = target_end_date - timedelta(days=364)

            # (b) Find observation closest to prior_target_date
            date_diffs = (df["date"] - pd.Timestamp(prior_target_date)).abs()
            idx_py_target = date_diffs.idxmin()
            py_target_date = df["date"].iloc[idx_py_target]
            py_target = float(df["admissions"].iloc[idx_py_target])

            # Check proximity: must be within 14 days
            if (py_target_date - pd.Timestamp(prior_target_date)).days > 14:
                # Fall through to fallback
                prediction = float(df["admissions"].iloc[-min(4, n) :].mean())
            else:
                # (c) current_recent_mean
                current_recent_mean = float(df["admissions"].iloc[-min(4, n) :].mean())

                # (d) Find py_recent_anchor
                py_recent_target_date = prior_target_date - timedelta(days=28)
                date_diffs2 = (df["date"] - pd.Timestamp(py_recent_target_date)).abs()
                idx_py_recent = date_diffs2.idxmin()
                py_recent_anchor_date = df["date"].iloc[idx_py_recent]

                # All observations within ±14 days of the anchor date
                mask = (df["date"] - py_recent_anchor_date).abs() <= pd.Timedelta(
                    days=14
                )
                py_recent_values = df["admissions"].loc[mask].values
                py_recent_mean = (
                    float(py_recent_values.mean()) if len(py_recent_values) > 0 else 0.0
                )

                # (e) Compute prediction via seasonal ratio
                if py_target > 0 and py_recent_mean > 0:
                    seasonal_ratio = py_target / py_recent_mean
                    prediction = current_recent_mean * seasonal_ratio
                else:
                    # (f) Fallback
                    prediction = current_recent_mean

            prediction = max(0.0, prediction)

        else:
            # --- Long-lag: prior-year same-week ---
            target_prior_year = target_end_date - timedelta(days=364)
            date_diffs = (df["date"] - pd.Timestamp(target_prior_year)).abs()
            idx = date_diffs.idxmin()
            prediction = float(df["admissions"].iloc[idx])

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median()) if n > 0 else 0.0
        prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"path": [{"mae": 525.7714285714286, "node_id": "n000"}, {"mae": 541.1142857142858, "node_id": "n003"}, {"mae": 589.2107832167442, "node_id": "n008"}], "reason": "mae_stagnation"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
