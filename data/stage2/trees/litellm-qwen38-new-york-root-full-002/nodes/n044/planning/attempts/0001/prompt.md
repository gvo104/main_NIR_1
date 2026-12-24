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
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 532.7142857142857, "summary": "A seasonal statistical model captures the recurring annual shape and projects the target week based on the full seasonal cycle, even when recent data is stale. Expected to outperform pure analogue w | SARIMA with Annual Seasonality (s=52) for NY influenza hospital admissions.\n\nMechanism: Fit SARIMA(p,0,q)(P,0,Q,52) models via grid search (p,q,P,Q in {0,1}),\nselect by AIC, and forecast h steps ahe"}, {"node_id": "n009", "status": "PASS", "mae": 461.78246111290366, "summary": "The annual analogue captures the seasonal position but ignores year-over-year intensity changes. Scaling the analogue by the ratio of recent activity to the same period last year adjusts for a light | Ratio-scaled annual analogue for NY influenza hospital admissions.\n\nMechanism:\n1. Find the annual analogue A: the observation closest to (target_end_date - 364 days).\n2. Compute a ratio R = mean(las"}, {"node_id": "n021", "status": "PASS", "mae": 360.92857142857144, "summary": "For the 7 long-lag origins, the parent's ratio scaling uses values from a different season (e.g., April peak) to adjust a November target, injecting noise. Replacing the single analogue + ratio with | Multi-year seasonal median for NY influenza hospital admissions.\n\nMechanism:\n1. Read task.json and history.csv.\n2. Compute gap_days = (target_end_date - last_date).days.\n3. If gap_days <= 21: foreca"}, {"node_id": "n044", "status": "PASS", "mae": 344.4657142857143, "summary": "When the last observed value is well below the seasonal analogue (last year's same calendar position), the flu season is still ramping up and pure persistence underestimates the target week. Applyin | Short-lag seasonal floor for NY influenza hospital admissions.\n\nMechanism:\n1. Read task.json and history.csv.\n2. Compute gap_days = (target_end_date - last_date).days.\n3. If gap_days <= 21 (short-la"}]
```

# Selected parent result

```json
{"mae": 344.4657142857143, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Short-lag seasonal floor for NY influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute gap_days = (target_end_date - last_date).days.
3. If gap_days <= 21 (short-lag branch):
   a. Find the seasonal analogue A: the history row whose date is closest to
      (target_end_date - 364 days). Use ±3 day tolerance. If no row found
      within ±3 days, widen to ±7 days. If still none, A = None.
   b. If A is not None and last_value < 0.5 * A:
      forecast = max(last_value, 0.4 * A)
   c. Else: forecast = last_value (persistence)
4. If gap_days > 21 (long-lag branch): multi-year seasonal median (same as parent).
5. Clip to max(0, forecast). Write prediction.json.

Rationale: When the last observed value is well below the seasonal analogue
(last year's same calendar position), the flu season is still ramping up and
pure persistence underestimates the target week. Applying a floor of 0.4× the
seasonal analogue when last_value < 0.5×analogue captures the expected seasonal
growth without overcommitting when the season is already at or above last
year's level. This is expected to reduce MAE on short-lag origins that fall in
the early-to-mid growth phase of the season.

Deterministic, no learned parameters, < 1 second runtime.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json") as f:
        task = json.load(f)

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # If history is empty, forecast = 0
    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = history["date"].iloc[-1]
    last_value = float(history["admissions"].iloc[-1])
    gap_days = (target_end_date - last_date).days

    if gap_days <= 21:
        # Short-lag branch with seasonal floor
        # Find seasonal analogue: closest row to (target_end_date - 364 days)
        analogue_target = target_end_date - pd.Timedelta(days=364)

        diffs = (history["date"] - analogue_target).abs()

        # Try ±3 days first
        mask_3 = diffs <= pd.Timedelta(days=3)

        if mask_3.any():
            # Find the closest one within ±3 days
            idx = diffs[mask_3].idxmin()
            A = float(history.loc[idx, "admissions"])
        else:
            # Widen to ±7 days
            mask_7 = diffs <= pd.Timedelta(days=7)
            if mask_7.any():
                idx = diffs[mask_7].idxmin()
                A = float(history.loc[idx, "admissions"])
            else:
                A = None

        if A is not None and last_value < 0.5 * A:
            forecast = max(last_value, 0.4 * A)
        else:
            forecast = last_value
    else:
        # Long-lag branch: multi-year seasonal median (same as parent)
        collected = []
        for k in range(1, 4):
            candidate_date = target_end_date - pd.Timedelta(days=364 * k)
            diffs = (history["date"] - candidate_date).abs()
            mask = diffs <= pd.Timedelta(days=3)
            if mask.any():
                collected.extend(history.loc[mask, "admissions"].tolist())

        if len(collected) >= 1:
            forecast = float(np.median(collected))
        else:
            forecast = float(history["admissions"].median())

    # Clip to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```
