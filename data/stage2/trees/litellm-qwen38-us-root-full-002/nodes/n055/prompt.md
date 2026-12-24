# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n055. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n026-d001", "hypothesis": "For long-lag origins where no fall data exists this year, the ratio of this year's spring flu intensity to last year's spring flu intensity provides a year-to-year signal that can conservatively scale the seasonal anchor, improving forecasts that currently ignore all recent observations.", "implementation_instructions": "For long-lag origins (gap_days > 21): (1) Compute seasonal_anchor as in the parent (nearest value to target-52w, or median of 48-56w window, or last value, or 0). (2) Identify this year's spring window: the last 8 weeks of available history. Compute spring_this = median of admissions in that window. (3) Identify last year's spring window: same calendar dates minus 52 weeks. Compute spring_ly = median of admissions in that window (nearest within 7 days for each date). (4) If spring_ly > 0, compute spring_scale = spring_this / spring_ly. Apply damped transfer: damped_scale = 1 + 0.3 * (spring_scale - 1). (5) Forecast = seasonal_anchor * damped_scale. (6) If spring_scale is non-finite or spring_ly <= 0, use raw seasonal_anchor. (7) Clamp to nonnegative. Required inputs: history.csv, task.json. Fallback: raw seasonal anchor when spring comparison is unavailable.", "rationale": "In the long_lag case, this year's spring tail is 2337 (2024-04-27) while last year's spring at the comparable date is 909 (2023-04-29), indicating a much stronger flu year. The parent uses the raw seasonal anchor 3422 (2023-11-18) with no adjustment, discarding this year-over-year intensity signal entirely.", "title": "Spring-intensity-scaled seasonal anchor for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"], "expected": "spring_this ≈ median of last 8 weeks (includes 2337), spring_ly includes 909 (2023-04-29). spring_scale > 1, so damped_scale > 1, and forecast = 3422 * damped_scale > 3422 (the raw seasonal anchor)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 4946.142151755334. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal shape ratio for short-lag origins, with damped trend and seasonal anchor fallbacks.

Mechanism:
- For short-lag origins (0 < gap_days <= 21), use last year's seasonal shape ratio:
  ratio = admissions(ly_target_date) / admissions(ly_current_date), where
  ly_current_date = last_observed_date - 52 weeks and ly_target_date = target_end_date - 52 weeks.
  The forecast is last_y * ratio. This captures non-linear acceleration during flu onset
  that a linear trend cannot.
- If the seasonal shape ratio cannot be computed (missing last-year observations, zero
  denominator, or non-finite ratio), fall back to the parent's damped linear trend
  (median slope of last up to 4 rows, 0.5 damping factor).
- If the damped trend also fails (fewer than 3 recent rows or no positive slope),
  fall back to the seasonal anchor (target - 52 weeks, nearest within 7 days, or
  median of 48-56 week window, or last_y, or 0).
- For long-lag origins (gap_days > 21), use the seasonal anchor directly.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deterministic O(n) per origin.

Deviation from parent: Replaced the damped linear trend as the primary short-lag
mechanism with the seasonal shape ratio, which better captures non-linear growth
during active flu season onset.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def find_nearest_value(df, target_date, max_days=7):
    """Find the admissions value for the row nearest to target_date within max_days."""
    if df.empty:
        return None
    diff = (df["date"] - target_date).dt.days.abs()
    near_mask = diff <= max_days
    if not near_mask.any():
        return None
    nearest_idx = diff[near_mask].idxmin()
    return float(df.loc[nearest_idx, "admissions"])


def compute_seasonal_anchor(df, target):
    """Compute seasonal anchor: value near target - 52 weeks."""
    anchor_date = target - timedelta(weeks=52)

    # Exact match
    exact = df[df["date"] == anchor_date]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])

    # Nearest within 7 days
    diff = (df["date"] - anchor_date).dt.days.abs()
    near_mask = diff <= 7
    if near_mask.any():
        nearest_idx = diff[near_mask].idxmin()
        return float(df.loc[nearest_idx, "admissions"])

    # Median of rows between target - 56 weeks and target - 48 weeks
    lower = target - timedelta(weeks=56)
    upper = target - timedelta(weeks=48)
    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
    if not window.empty:
        return float(window["admissions"].median())

    # Last value
    if not df.empty:
        return float(df.iloc[-1]["admissions"])

    return 0.0


def compute_damped_trend(df, last_date, last_y, gap_days):
    """Compute damped linear trend from last up to 4 recent rows. Returns None if preconditions fail."""
    cutoff = last_date - timedelta(days=35)
    recent = df[df["date"] >= cutoff]

    if len(recent) < 3:
        return None

    recent_tail = recent.tail(4).reset_index(drop=True)

    slopes = []
    for i in range(1, len(recent_tail)):
        delta_days = (recent_tail.loc[i, "date"] - recent_tail.loc[i - 1, "date"]).days
        if delta_days > 0:
            y_curr = float(recent_tail.loc[i, "admissions"])
            y_prev = float(recent_tail.loc[i - 1, "admissions"])
            slope_i = (y_curr - y_prev) / (delta_days / 7.0)
            slopes.append(slope_i)

    if not slopes:
        return None

    s = float(np.median(slopes))
    if not np.isfinite(s) or s <= 0:
        return None

    p = last_y + 0.5 * s * (gap_days / 7.0)
    if not np.isfinite(p) or p < 0:
        return None

    return p


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv(history_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last = df.iloc[-1]
        last_date = last["date"]
        last_y = float(last["admissions"])
        gap_days = (target - last_date).days

        prediction = None

        # Short-lag branch: try seasonal shape ratio first, then damped trend
        if 0 < gap_days <= 21:
            # Seasonal shape ratio
            ly_current_date = last_date - timedelta(weeks=52)
            ly_target_date = target - timedelta(weeks=52)

            ly_current_val = find_nearest_value(df, ly_current_date, max_days=7)
            ly_target_val = find_nearest_value(df, ly_target_date, max_days=7)

            if (
                ly_current_val is not None
                and ly_target_val is not None
                and ly_current_val > 0
            ):
                ratio = ly_target_val / ly_current_val
                if np.isfinite(ratio) and ratio >= 0:
                    p = last_y * ratio
                    if np.isfinite(p) and p >= 0:
                        prediction = p

            # Fallback: damped trend
            if prediction is None:
                prediction = compute_damped_trend(df, last_date, last_y, gap_days)

        # Long-lag or all fallbacks failed: seasonal anchor
        if prediction is None:
            prediction = compute_seasonal_anchor(df, target)

        prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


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
