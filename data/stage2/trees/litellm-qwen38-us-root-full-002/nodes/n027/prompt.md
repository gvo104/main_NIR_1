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

sample_id: n027. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n012-d001", "hypothesis": "The parent's long-lag seasonal anchor (last year's same-week value) assumes the next season will match last year's intensity. Scaling the anchor by the ratio of the most recent completed season's peak to the prior season's peak accounts for inter-seasonal variation and should reduce MAE on the 7 long-lag origins where the target is 161-203 days ahead.", "implementation_instructions": "1. Read history.csv and task.json as in the parent. Parse target_end_date.\n2. Compute last_date and gap_days. If gap_days <= 21, use the parent's short-lag damped-trend logic unchanged (or the seasonal shape ratio if that direction is also adopted).\n3. For the long-lag branch: compute the seasonal anchor as in the parent (target - 52 weeks, nearest ±7 days, or median of 48-56 week window, or last_y, or 0).\n4. Identify the most recent completed season's peak: find the maximum admissions value in the 6-month window ending at last_date (i.e., dates from last_date - 182 days to last_date). Call this peak_recent.\n5. Identify the prior season's peak: find the maximum admissions value in the 6-month window ending at last_date - 182 days (i.e., dates from last_date - 364 days to last_date - 182 days). Call this peak_prior.\n6. If peak_prior > 0 and both peaks are finite: ratio = peak_recent / peak_prior; prediction = seasonal_anchor * ratio.\n7. If peak_prior == 0 or peak_prior is not found (insufficient history): prediction = seasonal_anchor (no scaling).\n8. Clamp prediction to max(0, prediction). Write to ./working/prediction.json.", "rationale": "In the long_lag case, the seasonal anchor is 3422 (2023-11-18). The 2023-24 season peak visible in the history is 5911 (2024-03-23). The 2022-23 season values in the same history (starting 2022-10-01) show a lower peak (the representative rows show values in the 891-1618 range in Oct 2022, well below the 2023-24 peak). If the 2023-24 season was notably stronger, the 2024-25 season may also be somewhat stronger than 2023-24, justifying an upward adjustment to the 3422 anchor.", "title": "Season-intensity scaling for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-03-23", "2023-11-18", "2024-04-27"], "expected": "The seasonal anchor is 3422 (2023-11-18, nearest to target-52w=2023-11-16). The most recent season peak is 5911 (2024-03-23). The prior season peak (from history rows between 2022-10-01 and ~2023-04-27) is lower than 5911. Ratio > 1, so forecast = 3422 * ratio > 3422, above the parent's unscaled anchor."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5902.0. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Short-lag damped trend with seasonal fallback for weekly US influenza hospital admissions.

Mechanism:
- For short-lag origins (0 < gap_days <= 21), compute a damped linear trend from
  the last up to 4 recent rows (within 35 days of the last observation). The trend
  slope is the median of per-week slopes between consecutive pairs. The forecast
  is last_value + 0.5 * slope * (gap_days / 7). The 0.5 attenuation factor reduces
  overprediction during rapid onset/peak periods relative to the parent's 0.8 factor.
- For long-lag origins or when trend preconditions fail, use a seasonal anchor:
  the observation at target - 52 weeks (exact match, nearest within 7 days, or
  median of the 48-56 week window), falling back to the last observed value or 0.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deterministic O(n) per origin.

Deviation from parent: Changed damping multiplier from 0.8 to 0.5 in the short-lag
trend branch to reduce overprediction during active trend periods.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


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
        # Compute seasonal anchor as fallback
        seasonal_anchor = compute_seasonal_anchor(df, target)

        # Last observation
        last = df.iloc[-1]
        last_date = last["date"]
        last_y = float(last["admissions"])
        gap_days = (target - last_date).days

        prediction = None

        # Short-lag damped trend branch
        if 0 < gap_days <= 21:
            # Find rows with date >= last_date - 35 days
            cutoff = last_date - timedelta(days=35)
            recent = df[df["date"] >= cutoff]

            if len(recent) >= 3:
                # Take the last up to 4 rows
                recent_tail = recent.tail(4).reset_index(drop=True)

                # Compute per-week slopes between consecutive pairs
                slopes = []
                for i in range(1, len(recent_tail)):
                    delta_days = (
                        recent_tail.loc[i, "date"] - recent_tail.loc[i - 1, "date"]
                    ).days
                    if delta_days > 0:
                        y_curr = float(recent_tail.loc[i, "admissions"])
                        y_prev = float(recent_tail.loc[i - 1, "admissions"])
                        slope_i = (y_curr - y_prev) / (delta_days / 7.0)
                        slopes.append(slope_i)

                if slopes:
                    s = float(np.median(slopes))
                    if s > 0 and np.isfinite(s):
                        p = last_y + 0.5 * s * (gap_days / 7.0)
                        if np.isfinite(p) and p >= 0:
                            prediction = p

        # Fallback to seasonal anchor
        if prediction is None:
            prediction = seasonal_anchor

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
