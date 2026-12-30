# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n078. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n038-d000", "hypothesis": "Recent flu admissions in the short_lag case show a clear upward trend (2→34 over 6 weeks). The parent discards this slope entirely, using only the last point and a prior-year ratio. A linear trend extrapolation captures momentum and should outperform both pure persistence (which ignores slope) and the seasonal ratio (which can be noisy). Expected effect: for rising or falling short-lag sequences, the trend prediction lands between persistence and the seasonal ratio, reducing MAE on the 28 short-lag origins where momentum is informative.", "implementation_instructions": "Read history.csv and task.json as before. Compute gap_days = (target_end_date - d_last).days. If gap_days <= 28 (short-lag): take the last min(8, n) rows; assign x = 0,1,...,k-1 (weeks from first in window); fit OLS y = a + b*x using numpy.polyfit or manual least squares; compute x_target = (target_end_date - first_date_in_window).days / 7; prediction = a + b * x_target; clamp to max(0, prediction). Fallback: if fewer than 3 observations in the window, prediction = y_last. If gap_days > 28 (long-lag): compute y_target_prior = value at (target_end_date - 364 days) with 3-day tolerance; if found, prediction = y_target_prior; else prediction = y_last. If history is empty or result nonfinite/negative, output 0.0. Write to ./working/prediction.json.", "rationale": "The parent's short-lag branch uses y_last * (y_target_prior/y_last_prior), a single-ratio mechanism that ignores the slope of the last several weeks. In the short_lag fixed input, admissions rise from 2 to 34 over 6 weeks (slope ≈ 7/week), yet the parent predicts 64 (ratio) or 34 (persistence) without using the slope. The 28 short-lag origins (gap=14 days) all have 6+ recent weekly observations available, making a 6-point linear fit feasible and stable.", "title": "Linear trend extrapolation for short-lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-05", "2024-11-02", "2024-11-09"], "expected": "Positive slope branch: prediction > y_last (34) and < y_target_prior (102); specifically in range [40, 55] since OLS slope ≈ 7.0/week extrapolated 2 weeks gives ≈ 45"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 302.64295950380335. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Capped seasonal ratio for short-lag origins: weekly Illinois influenza hospital admissions.

Mechanism:
  - When the last observation is recent (gap_days <= 28), use the seasonal ratio:
    prediction = y_target_prior * clip(y_last / y_last_prior, 0.3, 3.0)
    where y_target_prior is the admissions value 52 weeks before target_end_date,
    and y_last_prior is the admissions value 52 weeks before d_last.
    The ratio is capped to [0.3, 3.0] to limit damage from unstable denominators
    when y_last_prior is small (early or late flu season).
  - When the last observation is stale (gap_days > 28), the ratio is unreliable
    because y_last and y_last_prior are from very different seasonal phases.
    In this case, use only the prior-year target-week value (y_target_prior)
    as an unscaled seasonal anchor.

  Fallbacks:
  - If y_target_prior is missing, fall back to y_last.
  - If y_last_prior is zero or missing in the short-gap branch, use y_target_prior unscaled.
  - If history is empty or result is nonfinite/negative, output 0.

Applicability: Best for origins where last year's data is available in history.
The gating at 28 days prevents the hazardous ratio when the last observation
is many weeks old (e.g., spring observation used to predict a fall/winter target).
The cap at [0.3, 3.0] addresses the parent's weakness: when y_last_prior is small
(early/late season), the uncapped ratio can be extreme, producing outsized errors.

Deviation from parent: Added np.clip(ratio, 0.3, 3.0) in the short-lag branch.
The parent (MAE 283.61) was worse than the persistence baseline (MAE 275.23),
indicating the seasonal ratio adds net error. The cap limits the damage from
unstable denominators while preserving the ratio's benefit when it is reasonable.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    task_path = "./input/task.json"
    with open(task_path, "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    history_path = "./input/history.csv"
    df = pd.read_csv(history_path, parse_dates=["date"])

    # Handle edge case: empty history
    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Sort by date and filter to observations published by issue_date
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Build date-to-admissions map and list of dates
    date_map = dict(zip(df["date"], df["admissions"]))
    dates = df["date"].tolist()

    # Get last observation
    d_last = df["date"].iloc[-1]
    y_last = float(df["admissions"].iloc[-1])

    # Compute gap in days between last observation and target
    gap_days = (target_end_date - d_last).days

    # Function to find value at a target date with 3-day tolerance
    def find_value(target_date, tol_days=3):
        """Find admissions value at target_date, allowing up to tol_days drift."""
        # Exact match first
        if target_date in date_map:
            return float(date_map[target_date])
        # Nearest within tolerance
        best_date = None
        best_diff = tol_days + 1
        for d in dates:
            diff = abs((d - target_date).days)
            if diff < best_diff:
                best_diff = diff
                best_date = d
        if best_date is not None and best_diff <= tol_days:
            return float(date_map[best_date])
        return None

    # Compute target_end_date - 364 (52 weeks before target)
    t_364 = target_end_date - pd.Timedelta(days=364)
    y_target_prior = find_value(t_364)

    # Compute d_last - 364 (52 weeks before last observation)
    dlast_364 = d_last - pd.Timedelta(days=364)
    y_last_prior = find_value(dlast_364)

    # Apply the lag-gated capped seasonal ratio logic
    if gap_days <= 28:
        # Short gap: use the capped seasonal ratio
        if y_target_prior is not None:
            if y_last_prior is not None and y_last_prior > 0:
                ratio = y_last / y_last_prior
                capped_ratio = float(np.clip(ratio, 0.3, 3.0))
                prediction = y_target_prior * capped_ratio
            else:
                # y_last_prior is 0 or missing; use seasonal value unscaled
                prediction = y_target_prior
        else:
            # No seasonal counterpart for target; fall back to last observation
            prediction = y_last
    else:
        # Long gap: ratio is unreliable, use unscaled prior-year target-week value
        if y_target_prior is not None:
            prediction = y_target_prior
        else:
            # No seasonal counterpart; fall back to last observation
            prediction = y_last

    # Ensure prediction is finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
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
