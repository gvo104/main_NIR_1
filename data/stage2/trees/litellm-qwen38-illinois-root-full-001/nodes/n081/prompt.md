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

sample_id: n081. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n039-d001", "hypothesis": "A 20% weight on the seasonal ratio captures directional seasonal information (e.g., flu is rising vs falling) without the full variance of the unbounded ratio. Since the ratio error is ~10 points above persistence on short-lag origins, limiting its influence to 20% reduces the maximum damage to ~2 points while retaining a small seasonal benefit when the ratio is correct. Expected MAE improvement of ~6-7 points over the parent.", "implementation_instructions": "1. Read ./input/task.json and ./input/history.csv. Filter to date <= issue_date, sort by date. 2. If empty, write 0. 3. Get d_last, y_last, gap_days. 4. If gap_days <= 28: (a) Find y_target_prior = value at target_end_date - 364d (3-day tolerance). (b) Find y_last_prior = value at d_last - 364d (3-day tolerance). (c) If y_target_prior is not None AND y_last_prior is not None AND y_last_prior > 0: seasonal_ratio = y_target_prior * y_last / y_last_prior; prediction = 0.8 * y_last + 0.2 * seasonal_ratio. (d) Else: prediction = y_last. 5. If gap_days > 28: compute t_364 = target_end_date - 364d. Collect all values in [t_364-14d, t_364+14d]. If found, prediction = mean; else prediction = y_last. 6. Clamp to nonnegative finite. 7. Write to ./working/prediction.json. Fallback: if any step fails or produces non-finite, use y_last.", "rationale": "The seasonal ratio (n018) is 8.38 MAE points worse than persistence overall, but the ratio is not uniformly wrong—it is directionally informative about seasonal phase. A damped blend hedges: when the ratio overestimates (as in the short_lag case where ratio=64 vs last=34), the 80% persistence weight limits the error; when the ratio is correct, the 20% weight still contributes.", "title": "Damped 80/20 seasonal blend for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "prediction is approximately 40.0, computed as 0.8*34 + 0.2*(102*34/54) = 27.2 + 12.8; the value must lie strictly between 34 and 64"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 284.5658782139822. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-week seasonal average for long-lag origins in weekly Illinois influenza hospital admissions.

Mechanism:
  - When the last observation is recent (gap_days <= 28), use the seasonal ratio:
    prediction = y_target_prior * y_last / y_last_prior
    where y_target_prior is the admissions value 52 weeks before target_end_date,
    and y_last_prior is the admissions value 52 weeks before d_last.
    This captures both seasonal pattern and current intensity.
  - When the last observation is stale (gap_days > 28), instead of using a single
    prior-year week (which is noisy), average over a ±2-week window (up to 5 weeks)
    centered on the prior-year target date (target_end_date - 364 days).
    This reduces variance and gives a more stable seasonal estimate.

  Fallbacks:
  - If no prior-year weeks found in the ±14-day window, fall back to y_last.
  - If y_last_prior is zero or missing in the short-gap branch, use y_target_prior unscaled.
  - If history is empty or result is nonfinite/negative, output 0.

Deviation from parent: The parent used a single prior-year week (with 3-day tolerance)
as the seasonal anchor for long-lag origins. This version averages over all weeks
within ±14 days of the prior-year target date, reducing the impact of a single
outlier week on the forecast.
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
        if target_date in date_map:
            return float(date_map[target_date])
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

    # Compute t - 364 (52 weeks before target)
    t_364 = target_end_date - pd.Timedelta(days=364)
    y_target_prior = find_value(t_364)

    # Compute d_last - 364 (52 weeks before last observation)
    dlast_364 = d_last - pd.Timedelta(days=364)
    y_last_prior = find_value(dlast_364)

    # Apply the lag-gated logic
    if gap_days <= 28:
        # Short gap: use the full seasonal ratio
        if y_target_prior is not None:
            if y_last_prior is not None and y_last_prior > 0:
                prediction = y_target_prior * y_last / y_last_prior
            else:
                # y_last_prior is 0 or missing; use seasonal value unscaled
                prediction = y_target_prior
        else:
            # No seasonal counterpart for target; fall back to last observation
            prediction = y_last
    else:
        # Long gap: average over ±14-day window around t_364
        window_start = t_364 - pd.Timedelta(days=14)
        window_end = t_364 + pd.Timedelta(days=14)
        window_values = []
        for d in dates:
            if window_start <= d <= window_end:
                window_values.append(float(date_map[d]))

        if window_values:
            prediction = float(np.mean(window_values))
        else:
            # No prior-year weeks in window; fall back to y_last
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
