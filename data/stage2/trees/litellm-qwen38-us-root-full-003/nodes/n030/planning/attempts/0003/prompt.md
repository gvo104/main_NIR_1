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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 7089.663265306122, "summary": "In the short-lag regime (≤28 days), the most recent weeks capture the current seasonal trajectory. A linear fit on the last 6-8 weeks, extrapolated to the target date, tracks the rising or falling p | Recent Linear Trend Extrapolation for weekly US influenza hospital admissions.\n\nMechanism:\n- Short-lag regime (target within 28 days of last observation): Fit OLS linear\n  trend on the last min(8, l"}, {"node_id": "n006", "status": "PASS", "mae": 10488.507885815605, "summary": "Replacing fixed-window OLS with Holt's double exponential smoothing (adaptive level and trend) will reduce MAE on the 28 short-lag origins because it weights recent observations more heavily and ada | Holt's Double Exponential Smoothing for weekly US influenza hospital admissions.\n\nMechanism:\n- Short-lag regime (gap_days <= 28): Apply Holt's method (alpha=0.3, beta=0.1)\n  over the full history. F"}, {"node_id": "n014", "status": "PASS", "mae": 4946.142151755334, "summary": "The ratio of last year's target-week value to last year's same-lag-week value captures the seasonal acceleration or deceleration. Multiplying the current observation by this ratio yields a forecast  | Seasonal Ratio Adjustment for weekly US influenza hospital admissions.\n\nMechanism:\n- Short-lag regime (gap_days <= 28): Compute the ratio of last year's\n  target-week value to last year's same-lag-w"}, {"node_id": "n030", "status": "PASS", "mae": 5931.565649602005, "summary": "The parent short-lag forecast uses only the last observed week and a single last-year ratio, which can be noisy when the current anchor or denominator is an outlier. Blending 50/50 with last year's  | Short-lag blend of seasonal ratio and target analogue for weekly US influenza\nhospital admissions.\n\nMechanism:\n- Short-lag regime (gap_days <= 28):\n  1. Compute last_obs_date and last_obs_admissions"}]
```

# Selected parent result

```json
{"mae": 5931.565649602005, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Short-lag blend of seasonal ratio and target analogue for weekly US influenza
hospital admissions.

Mechanism:
- Short-lag regime (gap_days <= 28):
  1. Compute last_obs_date and last_obs_admissions from the final history row.
  2. Find obs_a = closest row to (target_end_date - 364 days), valid if within 28 days.
  3. Find obs_b = closest row to (last_obs_date - 364 days), valid if within 28 days.
  4. If obs_a and obs_b are valid and obs_b_admissions > 0:
       ratio_pred = last_obs_admissions * obs_a_admissions / obs_b_admissions
     Otherwise:
       ratio_pred = last_obs_admissions
  5. If obs_a is valid and obs_a_admissions > 0:
       prediction = 0.5 * ratio_pred + 0.5 * obs_a_admissions
     Otherwise:
       prediction = ratio_pred

- Long-lag regime (gap_days > 28): Use the annual analogue directly.
    obs_c = observation closest to (target_end_date - 364 days)
    prediction = obs_c_admissions (if within 28 days, else 0.0)

Applicability: Blending the ratio-adjusted forecast with the last year's
target-week value reduces single-week ratio variance while preserving seasonal
adjustment. This is especially helpful when the current anchor or denominator
is an outlier relative to last year.

Deviation from parent: The parent uses only the ratio prediction in the
short-lag branch. This version blends 50/50 with the target analogue (obs_a)
when available, reducing variance from noisy single-week ratios.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = float(history["admissions"].iloc[0])
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs_admissions = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 28:
            # Long-lag: annual analogue
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs = (history["date"] - target_last_year).abs()
            idx = diffs.idxmin()
            min_diff = diffs.iloc[idx]

            if min_diff <= pd.Timedelta(days=28):
                prediction = float(history["admissions"].iloc[idx])
            else:
                prediction = 0.0
        else:
            # Short-lag: blend of seasonal ratio and target analogue
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            last_obs_analogue_date = last_obs_date - pd.Timedelta(days=364)

            # Find obs_a: closest to target_analogue_date
            diffs_a = (history["date"] - target_analogue_date).abs()
            idx_a = diffs_a.idxmin()
            min_diff_a = diffs_a.iloc[idx_a]
            obs_a_valid = min_diff_a <= pd.Timedelta(days=28)
            obs_a_admissions = float(history["admissions"].iloc[idx_a])

            # Find obs_b: closest to last_obs_analogue_date
            diffs_b = (history["date"] - last_obs_analogue_date).abs()
            idx_b = diffs_b.idxmin()
            min_diff_b = diffs_b.iloc[idx_b]
            obs_b_valid = min_diff_b <= pd.Timedelta(days=28)
            obs_b_admissions = float(history["admissions"].iloc[idx_b])

            # Compute ratio prediction
            if obs_a_valid and obs_b_valid and obs_b_admissions > 0:
                ratio_pred = last_obs_admissions * obs_a_admissions / obs_b_admissions
            else:
                ratio_pred = last_obs_admissions

            # Blend with target analogue if available
            if obs_a_valid and obs_a_admissions > 0:
                prediction = 0.5 * ratio_pred + 0.5 * obs_a_admissions
            else:
                prediction = ratio_pred

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"message": "planner must return exactly 2 directions", "reason": "response_format"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
