# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released data overview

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

# Independent sample

sample_id: n006. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n002-d000", "hypothesis": "Adjusting the same-week-last-year forecast by the mean ratio of recent observations to their 364-day-prior counterparts captures inter-season intensity differences while preserving seasonal shape. Expected to outperform linear trend extrapolation on short-lag origins where the recent 'trend' is actually the seasonal upswing, not a genuine level shift.", "implementation_instructions": "1. Load ./input/task.json and ./input/history.csv; parse dates, sort by date. 2. Compute target_ly = target_end_date - 364 days. 3. Find the observation whose date is closest to target_ly; call its value seasonal_base. If no observation exists within 21 days of target_ly, fall back to persistence (last observation value). 4. For each of the last 6 observations (date d, value v), find the observation closest to (d - 364 days) with value w. If w > 0, record ratio = v / w. 5. If at least one ratio exists: avg_ratio = mean(all ratios); pred = seasonal_base * avg_ratio. 6. If no ratios exist (all prior-year values are 0 or missing): pred = seasonal_base (plain seasonal naive). 7. If seasonal_base itself is unavailable: pred = last observation (persistence). 8. If fewer than 3 total rows: pred = mean of all rows. 9. Clip pred to [0, infinity); if non-finite, set to 0. 10. Write to ./working/prediction.json.", "rationale": "On the short_lag case, the parent's linear trend on recent values (30,30,70,130,89,142) extrapolates to ~184, but the same-week-last-year (2023-11-25) is 459. The concurrent ratio 142/231≈0.62 from the 2024-11-09 vs 2023-11-11 pair suggests this season is ~60% as intense, yielding an adjusted forecast of ~285 — far more realistic than 184 for peak November flu season.", "title": "Concurrent Season Ratio Adjustment", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Method takes the seasonal-ratio branch: identifies seasonal_base=459 at 2023-11-25, computes at least one concurrent ratio (142/231≈0.615 from the 2024-11-09 and 2023-11-11 pair), and outputs a forecast in the range [200, 350]."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 567.4522448979591. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Recent Linear Trend Extrapolation for weekly California influenza hospital admissions.

Mechanism: Fit OLS to the last 6 observations (x = 0..5), extrapolate to
target_end_date using the calendar-day gap. Falls back to seasonal naive
(same-week-last-year, i.e., closest observation to target_end_date - 364d)
when the gap from the last observation to target exceeds 28 days.
Uses the mean of all available rows if fewer than 3 observations exist.

Applicability: Optimal for short-lag regimes (gap <= 28 days) where recent
momentum is informative. The seasonal fallback handles long-lag origins where
the last observation is far from the target and trend extrapolation would be
unreliable.

Deviation: None from the stated plan.
"""

import json
import os

import numpy as np
import pandas as pd


def write_prediction(pred):
    """Write the forecast to the required output file."""
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


def main():
    # --- Read inputs ---
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    # --- Edge case: fewer than 3 rows ---
    if n < 3:
        pred = float(df["admissions"].mean())
        pred = max(0.0, pred)
        write_prediction(pred)
        return

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    # --- Main mechanism: linear trend extrapolation (gap <= 28 days) ---
    if 0 <= gap_days <= 28:
        recent = df.tail(6)
        y = recent["admissions"].values.astype(float)
        x = np.arange(len(y), dtype=float)

        if len(y) >= 2:
            # np.polyfit returns [slope, intercept] for degree 1
            slope, intercept = np.polyfit(x, y, 1)
            target_week_offset = gap_days / 7.0
            pred = intercept + slope * (len(y) - 1 + target_week_offset)
        else:
            pred = float(y.mean())

    # --- Fallback: seasonal naive (gap > 28 days) ---
    else:
        # Same week last year: 364 days = 52 weeks, preserves day-of-week
        target_ly = target_end_date - pd.Timedelta(days=364)
        # Find the observation whose date is closest to target_ly
        diffs = (df["date"] - target_ly).abs()
        idx = diffs.idxmin()
        pred = float(df["admissions"].iloc[idx])

    # --- Ensure finite and nonnegative ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


if __name__ == "__main__":
    main()
```

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
