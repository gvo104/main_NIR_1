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
[{"node_id": "n000", "status": "PASS", "mae": 275.22857142857146, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 308.63367346938776, "summary": "When recent observations show a clear directional trend (seasonal upswing or decline), a linear fit to the last 6-8 weeks extrapolated to the target date captures the short-term momentum. Best for s | Recent Linear Trend Extrapolation for weekly Illinois influenza hospital admissions.\n\nMechanism:\n- Primary (lag <= 30 days, last_obs > 5): OLS linear fit on last min(8, n) weeks,\n  extrapolated to t"}, {"node_id": "n006", "status": "PASS", "mae": 450.6, "summary": "The value at the same calendar position last year is a more stable predictor than linear trend extrapolation for weekly flu admissions. For the 28 short-lag origins (14-day horizon), the parent's 8- | Annual Analogue (Seasonal Naive) for weekly Illinois influenza hospital admissions.\n\nMechanism:\n- Compute analogue_date = target_end_date - 365 days.\n- Find the row in history whose date is closest "}, {"node_id": "n014", "status": "PASS", "mae": 261.26007257975914, "summary": "When the current flu season's intensity differs from last year's, the raw analogue is systematically biased. Scaling the target's analogue by the ratio of the most recent observation to its own anal | Analogue with year-over-year ratio correction for weekly Illinois influenza hospital admissions.\n\nMechanism:\n1. Compute analogue_date = target_end_date - 365 days.\n2. Find the closest row in history"}, {"node_id": "n030", "status": "PASS", "mae": 316.2589119340989, "summary": "Averaging the year-over-year ratio over the last 3 weeks instead of using only the last week's ratio reduces noise in the scaling factor, particularly when individual weekly counts are low (e.g., 2, | Multi-week ratio averaging for short-lag analogue forecasting of weekly Illinois influenza hospital admissions.\n\nMechanism:\n1. Compute target_lag = (target_end_date - last_obs_date).days.\n2. Find A "}]
```

# Selected parent result

```json
{"mae": 316.2589119340989, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Multi-week ratio averaging for short-lag analogue forecasting of weekly Illinois influenza hospital admissions.

Mechanism:
1. Compute target_lag = (target_end_date - last_obs_date).days.
2. Find A = closest history value to (target_end_date - 365 days) within 42 days.
3. If target_lag <= 56:
   a. For each of the last 3 observations (dates d1, d2, d3 with values v1, v2, v3),
      find its analogue (di - 365 days, closest within 42 days) with value Bi.
   b. Compute ratios ri = vi / Bi for each i where Bi > 0.
   c. If at least 2 valid ratios exist, ratio = mean(valid ratios), clamped to [0.2, 5.0].
      Prediction = A * ratio.
   d. If fewer than 2 valid ratios, fall back to parent's single-week ratio logic.
4. If target_lag > 56: prediction = A (no ratio correction; different season).
5. Fallback: if A is None, use last_obs_value.
6. Clamp to max(0, prediction); ensure finite.

Rationale: Averaging the year-over-year ratio over the last 3 weeks instead of using only
the last week's ratio reduces noise in the scaling factor, particularly when individual
weekly counts are low (e.g., 2, 1, 5 in early October). This produces a more stable
estimate of seasonal intensity drift, reducing MAE on short-lag origins.

Control check (sample n014):
- target_end_date = 2024-11-23, last_obs = 2024-11-09 (34 admissions)
- target_lag = 14 days <= 56
- Last 3 obs: 2024-10-26(12), 2024-11-02(27), 2024-11-09(34)
- A: analogue_date = 2023-11-23, closest is 2023-11-25 (102), diff=2 days
- B1: analogue of 2024-10-26 -> 2023-10-26, closest in history
- B2: analogue of 2024-11-02 -> 2023-11-02, closest in history
- B3: analogue of 2024-11-09 -> 2023-11-09, closest is 2023-11-11 (54), diff=2 days
- ratios = [12/B1, 27/B2, 34/54], prediction = 102 * mean(ratios)
- This differs from parent's 102*(34/54)≈64.2
"""

import json
import os

import numpy as np
import pandas as pd


def find_closest_analogue(df, target_date, max_days=42):
    """Find the row in df closest to target_date within max_days.
    Returns (value, date_diff_days) or (None, None) if no match."""
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs.iloc[idx].days
    if min_diff_days <= max_days:
        return float(df["admissions"].iloc[idx]), min_diff_days
    return None, None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_obs_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])

    # Step 2: Compute analogue for target
    analogue_date = target_end_date - pd.Timedelta(days=365)
    A, A_diff = find_closest_analogue(df, analogue_date, max_days=42)

    if A is None:
        # Step 5: Fallback - no adequate analogue for target
        prediction = last_obs_value
    else:
        # Compute target lag
        target_lag = (target_end_date - last_obs_date).days

        if target_lag <= 56:
            # Step 3: Multi-week ratio averaging
            last_3 = df.tail(3)
            ratios = []
            for i in range(len(last_3)):
                di = last_3["date"].iloc[i]
                vi = float(last_3["admissions"].iloc[i])
                di_analogue_date = di - pd.Timedelta(days=365)
                Bi, Bi_diff = find_closest_analogue(df, di_analogue_date, max_days=42)
                if Bi is not None and Bi > 0:
                    ri = vi / Bi
                    ratios.append(ri)

            if len(ratios) >= 2:
                # Step 3c: Average the ratios
                ratio = float(np.mean(ratios))
                ratio = float(np.clip(ratio, 0.2, 5.0))
                prediction = A * ratio
            else:
                # Step 3d: Fall back to parent's single-week logic
                last_analogue_date = last_obs_date - pd.Timedelta(days=365)
                B, B_diff = find_closest_analogue(df, last_analogue_date, max_days=42)
                if B is not None and B > 0:
                    ratio = last_obs_value / B
                    ratio = float(np.clip(ratio, 0.2, 5.0))
                    prediction = A * ratio
                else:
                    prediction = A
        else:
            # Step 4: target_lag > 56, no ratio correction
            prediction = A

    # Step 6: Clamp and ensure finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
