# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n049. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n023-d001", "hypothesis": "Averaging all observations within a +/-14-day window around the same calendar week last year reduces single-week noise in the long-lag forecast. The parent uses only the single closest observation, which can be an outlier. Expected to reduce MAE on the 7 long-lag origins by smoothing weekly variability in the seasonal reference.", "implementation_instructions": "Read history.csv and task.json. Compute lag_days. If lag_days <= 60: use the parent's damped trend extrapolation (last + 0.5*(last - second_to_last)) unchanged. If lag_days > 60: compute target_minus_1yr = target_end_date - 364 days. Step 1: find all rows where |date - target_minus_1yr| <= 14 days. If any exist, forecast = mean of their admissions. Step 2: if none in +/-14, expand to +/-28 days and take mean. Step 3: if still none, use median of same calendar month in previous year. Step 4: median of same calendar month any year. Step 5: median of all observations. Fallback for zero denominators: if no rows match at any step, use global median. Ensure forecast >= 0 and finite.", "rationale": "The parent's long-lag branch selects the single closest observation to target_end_date - 364d. In the long_lag check case, target_end_date - 364d = 2023-11-18 with value 123. The surrounding weeks (e.g., 2023-11-11: 88, 2023-11-25: 178 from calendar_rows of the short_lag case showing the same season) indicate weekly variability of +/-40 around the peak. Averaging the window stabilizes the estimate.", "title": "Window-averaged annual analogue for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "Long-lag branch taken (lag=203>60). Window-averaged annual analogue around 2023-11-18 yields a forecast near 123 (the value at that date), averaged with neighboring weeks within +/-14 days, expected in range 100-150."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 297.9428571428571. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Damped trend extrapolation for short-lag, annual analogue for long-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 60: use damped linear extrapolation:
    forecast = last + 0.5 * (last - second_to_last)
  This captures week-over-week momentum while the 0.5 damping factor
  prevents overshooting. When the series is flat (last == second_to_last),
  it reduces to persistence. When rising, it predicts above the last value;
  when falling, below.
  If only one observation is available, use that value.
- If lag_days > 60: fall back to the annual analogue hierarchy:
    1. Closest observation within ±14 days of (target_end_date - 364d)
    2. Closest observation within ±28 days of (target_end_date - 364d)
    3. Median of observations in the same calendar month of the previous year
    4. Median of observations in the same calendar month (any year)
    5. Median of all available observations

Rationale: The parent's mean-of-two discards the direction of change.
A damped linear extrapolation uses the trend signal while the 0.5 damping
factor prevents overshooting. In the check case (15 -> 55), the parent
gives 35 (under-predicts the current level), persistence gives 55 (ignores
momentum), and damped extrapolation gives 75 (acknowledges trend while
tempering it).

Control check: target_end_date=2024-11-23, last obs=2024-11-09 (lag=14d <= 60),
last=55, second_to_last=15, forecast = 55 + 0.5*(55-15) = 75.0.
"""

import json
import os
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback for empty history (should not occur per spec)
    if df.empty:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Compute lag: how many days between the last observed date and target_end_date
    last_observed_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 60:
        # Short-lag: damped linear extrapolation
        if len(df) >= 2:
            last = float(df["admissions"].iloc[-1])
            second_to_last = float(df["admissions"].iloc[-2])
            forecast = last + 0.5 * (last - second_to_last)
        else:
            forecast = float(df["admissions"].iloc[-1])
    else:
        # Long-lag: annual analogue with fallback hierarchy
        target_minus_1yr = target_end_date - pd.Timedelta(days=364)
        date_diff = (df["date"] - target_minus_1yr).abs()

        forecast = None

        # Step 1: closest within ±14 days
        mask_14 = date_diff <= pd.Timedelta(days=14)
        if mask_14.any():
            candidates = df[mask_14].copy()
            candidates["diff"] = (candidates["date"] - target_minus_1yr).abs()
            closest = candidates.loc[candidates["diff"].idxmin()]
            forecast = float(closest["admissions"])

        # Step 2: closest within ±28 days
        if forecast is None:
            mask_28 = date_diff <= pd.Timedelta(days=28)
            if mask_28.any():
                candidates = df[mask_28].copy()
                candidates["diff"] = (candidates["date"] - target_minus_1yr).abs()
                closest = candidates.loc[candidates["diff"].idxmin()]
                forecast = float(closest["admissions"])

        # Step 3: median of same calendar month in the previous year
        if forecast is None:
            target_month = target_end_date.month
            prev_year = target_end_date.year - 1
            mask_month_prev = (df["date"].dt.month == target_month) & (
                df["date"].dt.year == prev_year
            )
            if mask_month_prev.any():
                forecast = float(df.loc[mask_month_prev, "admissions"].median())

        # Step 4: median of same calendar month (any year)
        if forecast is None:
            mask_month = df["date"].dt.month == target_end_date.month
            if mask_month.any():
                forecast = float(df.loc[mask_month, "admissions"].median())

        # Step 5: median of all observations
        if forecast is None:
            forecast = float(df["admissions"].median())

    # Ensure nonnegative and finite
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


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
