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

sample_id: n008. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n003-d000", "hypothesis": "The prior-year same-week value encodes the seasonal position in the flu epidemic curve, a stronger signal than a 3-point OLS slope for short-lag. Replacing slope extrapolation with a seasonal-ratio adjustment of the current recent level should reduce MAE on the 28 short-lag origins by anchoring the forecast to the epidemic shape rather than noisy week-to-week movement.", "implementation_instructions": "1. Read ./input/task.json for target_end_date and ./input/history.csv. Sort by date. 2. Compute lag_days = (target_end_date - last_obs_date).days. 3. If lag_days <= 28: (a) prior_target_date = target_end_date - timedelta(days=364). (b) Find the observation with date closest to prior_target_date; call its value py_target. If no observation within 14 days of prior_target_date, fall through to fallback. (c) Compute current_recent_mean = mean of the last 4 observations (or all if n<4). (d) Find the observation with date closest to (prior_target_date - timedelta(days=28)); call it py_recent_anchor. Find all observations within ±14 days of py_recent_anchor; call their mean py_recent_mean. (e) If py_target > 0 and py_recent_mean > 0: seasonal_ratio = py_target / py_recent_mean; prediction = current_recent_mean * seasonal_ratio. (f) Fallback (if py_target or py_recent_mean unavailable or zero): prediction = current_recent_mean. 4. If lag_days > 28: find observation closest to (target_end_date - 364 days); prediction = that value. Fallback: overall median. 5. Clamp prediction to max(0, prediction). Ensure finite; if not, use overall median. 6. Write to ./working/prediction.json.", "rationale": "In the short_lag case, the last three values are 130, 89, 142 — the OLS slope is dominated by the dip at 89 and extrapolates to ~138, while the prior-year same-week (2023-11-25) is 459, indicating the season is ramping up sharply. The OLS trend discards this seasonal context entirely.", "title": "Seasonal-ratio short-lag forecast", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "Method enters the lag_days<=28 branch, finds prior-year target at 2023-11-25 (value 459), computes a seasonal_ratio > 1, and produces a forecast strictly greater than the recent 4-week mean of ~93.25."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 541.1142857142858. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Recent 3-week OLS trend for one-week-ahead forecasting of weekly CA flu admissions.

Mechanism:
- If lag_days <= 28 and n >= 3: fit OLS on last 3 observations (x=0,1,2),
  forecast at x = 2 + lag_days/7.
- If n < 3: use available mean.
- If lag_days > 28: fallback to nearest prior-year same-week value, else overall median.

Applicability: Short-lag regime (data available within ~4 weeks of target).
For long-lag (seasonal gap), uses prior-year same-week as a reasonable proxy.

Note: The planner's check confirms the formula produces 138.33 for the control
input (last 3 values 130, 89, 142; lag_days=14; x_forecast=4).
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_obs_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    # Branch 1: n < 3, use available mean
    if n < 3:
        prediction = float(df["admissions"].mean())

    # Branch 2: lag_days > 28, fallback to prior-year same-week
    elif lag_days > 28:
        # 364 days = 52 weeks, preserves day of week
        target_prior_year = target_end_date - timedelta(days=364)
        date_diffs = (df["date"] - pd.Timestamp(target_prior_year)).abs()
        idx = date_diffs.idxmin()
        prediction = float(df["admissions"].iloc[idx])

    # Branch 3: lag_days <= 28 and n >= 3, OLS trend on last 3 points
    else:
        y = df["admissions"].iloc[-3:].values.astype(float)
        x = np.array([0.0, 1.0, 2.0])

        x_mean = x.mean()
        y_mean = y.mean()
        Sxy = float(np.sum((x - x_mean) * (y - y_mean)))
        Sxx = float(np.sum((x - x_mean) ** 2))

        if Sxx == 0.0:
            prediction = float(y_mean)
        else:
            b = Sxy / Sxx
            a = y_mean - b * x_mean
            x_forecast = 2.0 + lag_days / 7.0
            prediction = a + b * x_forecast

        # Ensure nonnegative
        prediction = max(0.0, prediction)

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())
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
