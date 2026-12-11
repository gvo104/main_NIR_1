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
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 541.1142857142858, "summary": "Primary signal is the short-term slope from the last three observations. Expected effect: adds a small positive momentum adjustment for short_lag when the recent path is upward. Plausible for short_ | Recent 3-week OLS trend for one-week-ahead forecasting of weekly CA flu admissions.\n\nMechanism:\n- If lag_days <= 28 and n >= 3: fit OLS on last 3 observations (x=0,1,2),\n  forecast at x = 2 + lag_da"}, {"node_id": "n008", "status": "PASS", "mae": 589.2107832167442, "summary": "The prior-year same-week value encodes the seasonal position in the flu epidemic curve, a stronger signal than a 3-point OLS slope for short-lag. Replacing slope extrapolation with a seasonal-ratio  | Seasonal-ratio short-lag forecast for weekly CA flu admissions.\n\nMechanism:\n- If lag_days <= 28 (short-lag regime):\n  (a) Compute prior_target_date = target_end_date - 364 days.\n  (b) Find the obser"}, {"node_id": "n018", "status": "EXECUTION_ERROR", "mae": null, "summary": "The 28 lag-14 origins dominate MAE. Compared with persistence (525.77) and the 3-week slope (541.11), the parent's seasonal-ratio short forecast (589.21) is worse, so the latest released admissions  | Short-lag latest-value persistence with seasonal long-lag for weekly CA flu admissions.\n\nMechanism:\n- Read ./input/task.json and ./input/history.csv, sort by date.\n- If n == 0 or no finite admission"}]
```

# Selected parent result

```json
{"mae": null, "status": "ERROR", "successful_weeks": 28, "total_weeks": 35, "error_category": "execution", "error_messages": ["Traceback (most recent call last):\n  File \"/workspace/.stage0-7972330c032a45e9aee70227cf7f1ea9.py\", line 117, in <module>\n    main()\n  File \"/workspace/.stage0-7972330c032a45e9aee70227cf7f1ea9.py\", line 82, in main\n    date_diffs[~finite_mask] = pd.Timedelta(days=10**6)\n                               ^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"timedeltas.pyx\", line 1787, in pandas._libs.tslibs.timedeltas.Timedelta.__new__\nOverflowError: int too big to convert\n\nContainer exited with status 1.", "Traceback (most recent call last):\n  File \"/workspace/.stage0-be3a637b01364e43bb372d86ff809bae.py\", line 117, in <module>\n    main()\n  File \"/workspace/.stage0-be3a637b01364e43bb372d86ff809bae.py\", line 82, in main\n    date_diffs[~finite_mask] = pd.Timedelta(days=10**6)\n                               ^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"timedeltas.pyx\", line 1787, in pandas._libs.tslibs.timedeltas.Timedelta.__new__\nOverflowError: int too big to convert\n\nContainer exited with status 1.", "Traceback (most recent call last):\n  File \"/workspace/.stage0-edbe66981c4c49e0991c99d7d9546615.py\", line 117, in <module>\n    main()\n  File \"/workspace/.stage0-edbe66981c4c49e0991c99d7d9546615.py\", line 82, in main\n    date_diffs[~finite_mask] = pd.Timedelta(days=10**6)\n                               ^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"timedeltas.pyx\", line 1787, in pandas._libs.tslibs.timedeltas.Timedelta.__new__\nOverflowError: int too big to convert\n\nContainer exited with status 1."]}
```

# Selected parent source

```python
"""
Short-lag latest-value persistence with seasonal long-lag for weekly CA flu admissions.

Mechanism:
- Read ./input/task.json and ./input/history.csv, sort by date.
- If n == 0 or no finite admissions, write 0.
- Compute lag_days = (target_end_date - last_obs_date).days.
- If lag_days <= 28: prediction = last finite admissions (persistence).
  Rationale: the 28 lag-14 origins dominate MAE, and the latest released
  admissions are the safer short-horizon level signal compared to seasonal
  ratio methods that dilute the most recent value's weight.
- If lag_days > 28 (long-lag / seasonal gap):
  prior_date = target_end_date - timedelta(364)
  Find the closest finite historical row to prior_date.
  If its date distance is <= 21 days: prediction = that admissions value.
  Otherwise: prediction = mean of finite admissions in the last min(4, n) rows,
  or 0 if none are finite.
- Final safety: if prediction is not finite, use median of finite admissions;
  if that is also unavailable, use 0. Then max(0, prediction).

Applicability: Designed to improve on the parent's seasonal-ratio approach
in the short-lag regime by simply persisting the latest observation, which
performs better in the level-regime weeks that dominate the 35-origin MAE.
The long-lag branch preserves the parent's prior-year seasonal logic with a
slightly relaxed 21-day tolerance.

Deviation note: The short-lag branch is simplified from the parent's
seasonal-ratio to pure persistence based on empirical evidence that the
28 lag-14 origins (where persistence scores ~525.77 MAE) outperform the
seasonal ratio (~589.21 aggregate). The long-lag tolerance is widened from
14 to 21 days to reduce fallback frequency in the 161-203 day gap regime.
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

    # Ensure admissions column is numeric
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

    # Check for any finite admissions
    finite_mask = np.isfinite(df["admissions"].values)

    if n == 0 or not finite_mask.any():
        prediction = 0.0
    else:
        # Find the last row with a finite admissions value
        finite_indices = np.where(finite_mask)[0]
        last_finite_idx = finite_indices[-1]
        last_obs_date = df["date"].iloc[last_finite_idx]
        last_finite_value = float(df["admissions"].iloc[last_finite_idx])

        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: persistence on last finite admissions
            prediction = last_finite_value
        else:
            # Long-lag: prior-year seasonal
            prior_date = target_end_date - timedelta(days=364)
            prior_ts = pd.Timestamp(prior_date)

            # Find closest finite historical row to prior_date
            date_diffs = (df["date"] - prior_ts).abs()
            # Only consider rows with finite admissions
            date_diffs[~finite_mask] = pd.Timedelta(days=10**6)
            idx_closest = date_diffs.idxmin()
            closest_date = df["date"].iloc[idx_closest]
            closest_value = float(df["admissions"].iloc[idx_closest])
            date_distance = abs((closest_date - prior_ts).days)

            if date_distance <= 21:
                prediction = closest_value
            else:
                # Fallback: mean of finite admissions in last min(4, n) rows
                last_k = min(4, n)
                tail = df["admissions"].iloc[-last_k:]
                tail_finite = tail[np.isfinite(tail.values)]
                if len(tail_finite) > 0:
                    prediction = float(tail_finite.mean())
                else:
                    prediction = 0.0

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        if n > 0 and finite_mask.any():
            prediction = float(df["admissions"].loc[finite_mask].median())
        else:
            prediction = 0.0
        prediction = max(0.0, prediction)

    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```
