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
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 349.74285714285713, "summary": "The most recent observation is the best single estimate of the current level. In short_lag (14-day gap), the last value (55) reflects the current state of season onset and is a reasonable 2-week-ahe | Persistence forecast with seasonal-naive fallback for weekly NY influenza admissions.\n\nMechanism:\n  - If the gap between the last observed date and target_end_date is <= 28 days,\n    use the last ob"}, {"node_id": "n004", "status": "PASS", "mae": 334.0398536576485, "summary": "When gap ≤ 28 days, scaling last year's seasonal value by the ratio of this year's last observation to last year's same-period observation better captures the expected 2-week-ahead level than pure p | Seasonal-ratio short-lag forecast for weekly NY influenza admissions.\n\nMechanism:\n  - If the gap between the last observed date and target_end_date is <= 28 days (short-lag branch):\n    1. Compute t"}, {"node_id": "n011", "status": "PASS", "mae": 324.4021405887049, "summary": "The seasonal ratio can be noisy when recent_last_year is small (early season) or when the ratio is extreme. Taking the geometric mean of the seasonal-ratio prediction and the last observed value (pe | Geometric mean of seasonal-ratio and persistence for weekly NY influenza admissions.\n\nMechanism:\n  - If the gap between the last observed date and target_end_date is <= 28 days (short-lag branch):\n "}, {"node_id": "n024", "status": "PASS", "mae": 337.5988095640602, "summary": "In the 28 origins with 14-28 day gaps, a one-week current/last-year ratio can be noisy or unstable when last-year counts are low. Shrinking that ratio toward 1 with the previous-week ratio and a uni | Stabilized short-lag seasonal ratio with geometric mean persistence blend.\n\nMechanism:\n  - If gap between last observed date and target_end_date <= 28 days (short-lag branch):\n    1. target_last_yea"}]
```

# Selected parent result

```json
{"mae": 337.5988095640602, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Stabilized short-lag seasonal ratio with geometric mean persistence blend.

Mechanism:
  - If gap between last observed date and target_end_date <= 28 days (short-lag branch):
    1. target_last_year = target_end_date - 364 days
    2. seasonal_val = admissions closest to target_last_year
    3. recent_last_year = admissions closest to last_date - 364 days
    4. last_ratio = last_val / recent_last_year (or 1.0 if recent_last_year <= 0)
    5. prev_current = admissions closest to last_date - 7 days
    6. prev_last_year = admissions closest to (prev_current_date - 364 days)
    7. prev_ratio = prev_current / prev_last_year (if prev_last_year > 0)
    8. Build list [last_ratio, 1.0], append prev_ratio if available
    9. Clip each ratio to [0.25, 4.0]
    10. robust_ratio = median (average of middle two if even count)
    11. seasonal_pred = seasonal_val * robust_ratio
    12. prediction = sqrt(max(seasonal_pred, 0) * max(last_val, 1))
  - If gap > 28 days (long-lag branch): seasonal naive (value closest to target_end_date - 364 days).

Applicability:
  - Short gaps (<= 28 days): The median-based robust ratio shrinks noisy year-over-year
    ratios toward 1.0, reducing tail errors when last-year counts are low and the
    raw ratio is unstable. The geometric mean with persistence then provides a
    conservative blend.
  - Long gaps (> 28 days): Anchor to same calendar period last year (seasonal naive).

Deviation from parent: Replaces the raw last_ratio with a robust median of
[last_ratio, 1.0, prev_ratio] (clipped to [0.25, 4.0]), which stabilizes the
seasonal-ratio component against noisy single-week comparisons.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Handle empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag branch: stabilized seasonal ratio with geometric mean
        target_last_year = target_end_date - pd.Timedelta(days=364)

        # Find observation closest to target_last_year
        diffs_seasonal = (df["date"] - target_last_year).abs()
        idx_seasonal = diffs_seasonal.idxmin()
        seasonal_val = float(df["admissions"].iloc[idx_seasonal])

        # Find observation closest to last_date - 364 days
        last_obs_last_year = last_date - pd.Timedelta(days=364)
        diffs_recent = (df["date"] - last_obs_last_year).abs()
        idx_recent = diffs_recent.idxmin()
        recent_last_year = float(df["admissions"].iloc[idx_recent])

        # Compute last_ratio
        if recent_last_year > 0:
            last_ratio = last_val / recent_last_year
        else:
            last_ratio = 1.0

        # Compute prev_ratio
        prev_current_date = last_date - pd.Timedelta(days=7)
        diffs_prev = (df["date"] - prev_current_date).abs()
        idx_prev = diffs_prev.idxmin()
        prev_current = float(df["admissions"].iloc[idx_prev])
        prev_current_actual_date = df["date"].iloc[idx_prev]

        prev_last_year_date = prev_current_actual_date - pd.Timedelta(days=364)
        diffs_prev_ly = (df["date"] - prev_last_year_date).abs()
        idx_prev_ly = diffs_prev_ly.idxmin()
        prev_last_year = float(df["admissions"].iloc[idx_prev_ly])

        # Build ratio list with unit prior
        ratio_list = [last_ratio, 1.0]
        if prev_last_year > 0:
            prev_ratio = prev_current / prev_last_year
            ratio_list.append(prev_ratio)

        # Clip each ratio to [0.25, 4.0]
        ratio_list = [max(0.25, min(4.0, r)) for r in ratio_list]

        # Compute median (average of middle two if even count)
        ratio_list_sorted = sorted(ratio_list)
        n = len(ratio_list_sorted)
        if n % 2 == 1:
            robust_ratio = ratio_list_sorted[n // 2]
        else:
            robust_ratio = (
                ratio_list_sorted[n // 2 - 1] + ratio_list_sorted[n // 2]
            ) / 2.0

        # Seasonal prediction using robust ratio
        seasonal_pred = seasonal_val * robust_ratio

        # Geometric mean with persistence
        prediction = (max(seasonal_pred, 0.0) * max(last_val, 1.0)) ** 0.5
    else:
        # Long-lag branch: seasonal naive
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        prediction = float(df["admissions"].iloc[idx])

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = last_val if np.isfinite(last_val) else 0.0
    prediction = max(0.0, float(prediction))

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
