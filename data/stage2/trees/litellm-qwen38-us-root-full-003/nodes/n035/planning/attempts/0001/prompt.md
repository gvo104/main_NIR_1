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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 7089.663265306122, "summary": "In the short-lag regime (≤28 days), the most recent weeks capture the current seasonal trajectory. A linear fit on the last 6-8 weeks, extrapolated to the target date, tracks the rising or falling p | Recent Linear Trend Extrapolation for weekly US influenza hospital admissions.\n\nMechanism:\n- Short-lag regime (target within 28 days of last observation): Fit OLS linear\n  trend on the last min(8, l"}, {"node_id": "n007", "status": "PASS", "mae": 7696.007819761567, "summary": "Scaling the annual analogue by the ratio of the current season's last-observed value to the same calendar week last year will improve accuracy on the 7 long-lag origins by capturing the relative int | Seasonal Ratio Scaling for Long-Lag weekly US influenza hospital admissions.\n\nMechanism:\n- Short-lag regime (target within 28 days of last observation): Fit OLS linear\n  trend on the last min(8, len"}, {"node_id": "n016", "status": "PASS", "mae": 6858.803088129362, "summary": "For targets within 28 days of the last released week, the parent's OLS trend uses only the last 8 weeks and can over-extrapolate a steep flu upturn. Anchoring the forecast to the same calendar week  | Short-lag seasonal-anchor forecast for weekly US influenza hospital admissions.\n\nMechanism:\n- Short-lag regime (target within 28 days of last observation): Seasonal anchor\n  using calendar-aligned p"}, {"node_id": "n035", "status": "PASS", "mae": 7486.230623575394, "summary": "At 161–203 day lead times the single-point ratio (last_value / B) is high-variance because one week's admissions can be an outlier within the seasonal tail. Replacing it with the median of weekly ra | Multi-week median ratio for long-lag forecasting of weekly US influenza hospital admissions.\n\nMechanism:\n- Short-lag regime (target within 28 days of last observation): Seasonal anchor\n  using calen"}]
```

# Selected parent result

```json
{"mae": 7486.230623575394, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Multi-week median ratio for long-lag forecasting of weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target within 28 days of last observation): Seasonal anchor
  using calendar-aligned prior-year values (unchanged from parent).

- Long-lag regime (target > 28 days from last observation): Multi-week median ratio
  (1) target_analogue_date = target_end_date - 364 days
  (2) A = admissions at history date closest to target_analogue_date
  (3) If A <= 0 or not finite: prediction = last_value
  (4) W = min(8, n). For each of the last W rows (index n-W through n-1):
      a. d_i = history.date.iloc[i], v_i = history.admissions.iloc[i]
      b. Find the history row whose date is closest to d_i - 364 days.
         Let its value be p_i and distance dist_i (in days).
      c. If p_i > 0 and dist_i <= 21: record ratio_i = v_i / p_i
  (5) If >= 3 valid ratios: prediction = A * median(ratios)
  (6) If 1-2 valid ratios: prediction = A * mean(ratios)
  (7) If 0 valid ratios: prediction = A (if A > 0 and finite), else last_value
  (8) Clamp prediction to >= 0

Rationale: At 161-203 day lead times, the single-point ratio (last_value / B) is
high-variance because one week's admissions can be an outlier within the seasonal
tail. Replacing it with the median of weekly ratios over the last min(8, n) weeks
(each compared to its 364-day-prior counterpart) reduces ratio variance and
stabilizes the long-lag forecast.

No new dependencies beyond the parent. All calendar alignment uses actual dates.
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
    elif n < 3:
        prediction = float(history["admissions"].iloc[-1])
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs_value = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 28:
            # Long-lag: Multi-week median ratio
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            diffs_a = (history["date"] - target_analogue_date).abs()
            idx_a = diffs_a.idxmin()
            A = float(history["admissions"].iloc[idx_a])

            if not np.isfinite(A) or A <= 0:
                prediction = last_obs_value
            else:
                W = min(8, n)
                ratios = []
                for i in range(n - W, n):
                    d_i = history["date"].iloc[i]
                    v_i = float(history["admissions"].iloc[i])
                    target_prior = d_i - pd.Timedelta(days=364)
                    diffs_prior = (history["date"] - target_prior).abs()
                    idx_prior = diffs_prior.idxmin()
                    p_i = float(history["admissions"].iloc[idx_prior])
                    dist_i = abs((history["date"].iloc[idx_prior] - target_prior).days)

                    if p_i > 0 and np.isfinite(p_i) and dist_i <= 21:
                        ratios.append(v_i / p_i)

                if len(ratios) >= 3:
                    median_ratio = float(np.median(ratios))
                    prediction = A * median_ratio
                elif len(ratios) >= 1:
                    mean_ratio = float(np.mean(ratios))
                    prediction = A * mean_ratio
                else:
                    prediction = A

            prediction = max(0.0, prediction)
        else:
            # Short-lag: Seasonal anchor (unchanged from parent)
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            comparable_date = last_obs_date - pd.Timedelta(days=364)

            # Find A: closest to target_analogue_date
            diffs_a = (history["date"] - target_analogue_date).abs()
            idx_a = diffs_a.idxmin()
            A_date = history["date"].iloc[idx_a]
            A = float(history["admissions"].iloc[idx_a])

            # Find B: closest to comparable_date
            diffs_b = (history["date"] - comparable_date).abs()
            idx_b = diffs_b.idxmin()
            B_date = history["date"].iloc[idx_b]
            B = float(history["admissions"].iloc[idx_b])

            # Check if closest dates are within 84 days of their anchors
            a_dist = abs((A_date - target_analogue_date).days)
            b_dist = abs((B_date - comparable_date).days)

            if a_dist > 84 or b_dist > 84:
                prediction = last_obs_value
            else:
                if B > 0 and np.isfinite(B):
                    ratio = last_obs_value / B
                    ratio = float(np.clip(ratio, 0.5, 2.0))
                    if A > 0 and np.isfinite(A):
                        prediction = A * ratio
                    else:
                        prediction = last_obs_value
                else:
                    if A > 0 and np.isfinite(A):
                        prediction = A
                    else:
                        prediction = last_obs_value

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
