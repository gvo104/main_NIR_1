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
[{"node_id": "n000", "status": "PASS", "mae": 407.74285714285713, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 667.2857142857143, "summary": "Primary signal: admissions at the same calendar period one year prior. Expected effect: captures the seasonal peak/trough pattern. Plausible in both lag regimes, especially long_lag where recent dat | Annual Analogue forecast for weekly Florida influenza hospital admissions.\n\nMechanism: The primary signal is the admissions value at the same calendar\nperiod one year prior (target_end_date - 364 da"}, {"node_id": "n005", "status": "PASS", "mae": 529.0077587981308, "summary": "The raw annual analogue assumes this year's flu intensity at a given calendar position equals last year's. Scaling the analogue by a damped ratio of this year's recent level to last year's same-peri | Damped ratio-scaled annual analogue for weekly Florida influenza hospital admissions.\n\nMechanism:\n1. Compute the annual analogue: find the admissions value at the calendar position\n   one year befor"}, {"node_id": "n013", "status": "PASS", "mae": 591.9588360098141, "summary": "Averaging admissions over a +/-14-day window around the 1-year analogue date (and blending with a 2-year analogue if available) reduces week-to-week noise in the seasonal reference. This should lowe | Multi-reference seasonal local-mean ensemble for weekly Florida influenza hospital admissions.\n\nMechanism:\n1. Compute the 1-year analogue date (target_end_date - 364 days) and the 2-year\n   analogue"}, {"node_id": "n029", "status": "PASS", "mae": 929.8206926367429, "summary": "The parent scales a seasonal reference by a damped ratio of recent-to-baseline level. An alternative is to start from the current level (exponentially weighted to capture trend) and multiply by a se | Exponentially-weighted level with seasonal position ratio for weekly Florida influenza hospital admissions.\n\nMechanism:\n1. Read ./input/task.json for target_end_date. Read ./input/history.csv, parse"}]
```

# Selected parent result

```json
{"mae": 929.8206926367429, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Exponentially-weighted level with seasonal position ratio for weekly Florida influenza hospital admissions.

Mechanism:
1. Read ./input/task.json for target_end_date. Read ./input/history.csv, parse dates, sort ascending.
2. If fewer than 10 rows, write median of admissions as prediction and exit.
3. Estimate current_level via exponential weighted average of all admissions with half-life = 28 days.
   Weight for observation i: w_i = 0.5^((last_date - date_i).days / 28).
   current_level = sum(w_i * admissions_i) / sum(w_i).
4. Estimate seasonal position ratio:
   a. target_analogue_date = target_end_date - 364 days. Find the history row closest to this date (within 21 days). Call its value target_seasonal.
   b. current_analogue_date = last_obs_date - 364 days. Find the history row closest to this date (within 21 days). Call its value current_seasonal.
   c. If both found and current_seasonal > 0: seasonal_ratio = target_seasonal / current_seasonal.
   d. If current_seasonal == 0 or not found: seasonal_ratio = 1.0.
   e. Cap seasonal_ratio at [0.2, 5.0] to prevent extreme values.
5. prediction = current_level * seasonal_ratio.
6. Fallback: if prediction is not finite or negative, use median of all admissions.
7. Write {"prediction": float(prediction)} to ./working/prediction.json.

Applicability: This approach captures both the current trajectory (via EWMA) and the expected seasonal shift
(via the ratio of target season level to current season level from prior years). Unlike the parent's damped
ratio approach which under-corrects in strong seasonal transitions (e.g., April-to-November), this method
directly scales the current level by the full seasonal ratio, providing better correction when the seasonal
position changes dramatically.

No material deviation from the assigned direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Step 1: Read task.json for target_end_date
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    # Step 2: Fallback for insufficient history
    if n_rows < 10:
        prediction = float(df["admissions"].median())
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Step 3: Estimate current_level via EWMA with half-life = 28 days
    last_date = df["date"].iloc[-1]
    dates = df["date"].values
    admissions = df["admissions"].values.astype(float)

    # Compute weights: w_i = 0.5^((last_date - date_i).days / 28)
    time_diffs = (last_date - pd.Series(dates)).dt.days.values.astype(float)
    weights = 0.5 ** (time_diffs / 28.0)
    current_level = float(np.sum(weights * admissions) / np.sum(weights))

    # Step 4: Estimate seasonal position ratio
    # a. target_analogue_date = target_end_date - 364 days
    target_analogue_date = target_end_date - pd.Timedelta(days=364)
    target_diffs = (df["date"] - target_analogue_date).abs()
    target_idx = target_diffs.idxmin()
    target_diff_days = target_diffs[target_idx]

    if target_diff_days <= pd.Timedelta(days=21):
        target_seasonal = float(df.loc[target_idx, "admissions"])
    else:
        target_seasonal = None

    # b. current_analogue_date = last_obs_date - 364 days
    current_analogue_date = last_date - pd.Timedelta(days=364)
    current_diffs = (df["date"] - current_analogue_date).abs()
    current_idx = current_diffs.idxmin()
    current_diff_days = current_diffs[current_idx]

    if current_diff_days <= pd.Timedelta(days=21):
        current_seasonal = float(df.loc[current_idx, "admissions"])
    else:
        current_seasonal = None

    # c/d. Compute seasonal ratio
    if (
        target_seasonal is not None
        and current_seasonal is not None
        and current_seasonal > 0
    ):
        seasonal_ratio = target_seasonal / current_seasonal
    else:
        seasonal_ratio = 1.0

    # e. Cap seasonal_ratio
    seasonal_ratio = max(0.2, min(5.0, seasonal_ratio))

    # Step 5: prediction
    prediction = current_level * seasonal_ratio

    # Step 6: Fallback
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())

    # Step 7: Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"path": [{"mae": 529.0077587981308, "node_id": "n005"}, {"mae": 591.9588360098141, "node_id": "n013"}, {"mae": 929.8206926367429, "node_id": "n029"}], "reason": "mae_stagnation"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
