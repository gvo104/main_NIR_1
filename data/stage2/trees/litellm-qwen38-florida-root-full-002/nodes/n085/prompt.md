# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n085. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n041-d001", "hypothesis": "Blending the last observation with the same-week-last-year value at 50/50 captures both the current admission level and the expected seasonal trajectory. When the season is ramping (as shown by the sharp 101→347 increase in recent rows), pure persistence under-predicts the target week; the seasonal anchor pulls the forecast toward the expected seasonal level.", "implementation_instructions": "Read task.json and history.csv. Compute gap = (target_end_date - last_obs_date).days. If gap <= 28: find the observation in history whose date is closest to (target_end_date - 364 days). If the closest observation is within 21 days of that target date, let swly = its admissions value; prediction = 0.5 * last_obs + 0.5 * swly. If no observation is within 21 days of target-364d, fall back to pure persistence (prediction = last_obs). If gap > 28: use multi-year month+week-of-month average (M = target month, W = ceil(target day / 7); mean of matching rows; fallback to overall mean). If history is empty: prediction = 0.0. Ensure finite and nonnegative. Write to ./working/prediction.json.", "rationale": "In the short_lag case, recent rows show a sharp increase (101→347 in one week) while the same week last year (2023-11-25) recorded 701 admissions. Pure persistence predicts 347, which may under-estimate if the seasonal ramp continues. A 50/50 blend (524) hedges between current level and seasonal expectation, reducing MAE when the season is in a consistent phase but the current year's level differs from last year's.", "title": "Seasonal-blend persistence for short lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25"], "expected": "The closest observation to 2024-11-23 minus 364 days (i.e., 2023-11-24) is 2023-11-25 (admissions=701, 1 day off, within 21-day window). Prediction = 0.5*347 + 0.5*701 = 524.0."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 420.4357142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Same-month-last-year average for long lag (n019-d001).

Mechanism:
- Compute gap = (target_end_date - last_observation_date).days
- If gap <= 28: use the last observation's admissions value (persistence).
- If gap > 28:
    M = target_end_date.month, Y = target_end_date.year - 1
    Filter history to rows where month == M and year == Y.
    If count > 0: prediction = mean of those admissions.
    This captures the most recent year's seasonal intensity using multiple
    data points (more robust than a single week) while remaining current
    (more responsive than multi-year averaging).
    Fallback: if no observations in that month/year, use multi-year
    month + week-of-month average. If still no match, use overall mean.
- If history is empty: prediction = 0.0.
- Ensure prediction is finite and nonnegative.

Deviation from parent: The parent selects the single closest observation to
(target_end_date - 364 days) within a ±21-day window. This implementation
averages ALL observations from the same calendar month in the previous year,
which is more robust to weekly noise and better captures the overall seasonal
level when flu intensity shifts between consecutive seasons.
"""

import json
import math
import os
import pandas as pd


def week_of_month(day_of_month):
    """Compute week-of-month as ceil(day_of_month / 7)."""
    return math.ceil(day_of_month / 7)


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Fallback: if history is empty, output 0.0
    if df.empty:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Compute gap between last observation and target end date
    last_obs_date = df["date"].iloc[-1]
    gap = (target_end_date - last_obs_date).days

    if gap <= 28:
        # Persistence: use last observation's admissions value
        prediction = float(df["admissions"].iloc[-1])
    else:
        # Seasonal branch: same-month-last-year average
        M = target_end_date.month
        Y = target_end_date.year - 1

        # Filter to rows where month == M and year == Y
        df["month"] = df["date"].dt.month
        df["year"] = df["date"].dt.year

        same_month_last_year = df[(df["month"] == M) & (df["year"] == Y)]

        if len(same_month_last_year) > 0:
            # Average all observations from that month in the previous year
            prediction = float(same_month_last_year["admissions"].mean())
        else:
            # Fallback: multi-year month + week-of-month average
            W = week_of_month(target_end_date.day)
            df["dom"] = df["date"].dt.day
            df["wom"] = df["dom"].apply(week_of_month)

            matches = df[(df["month"] == M) & (df["wom"] == W)]

            if len(matches) > 0:
                prediction = float(matches["admissions"].mean())
            else:
                # Further fallback: overall mean of available history
                prediction = float(df["admissions"].mean())

    # Ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = float(df["admissions"].mean())
    prediction = max(0.0, prediction)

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
