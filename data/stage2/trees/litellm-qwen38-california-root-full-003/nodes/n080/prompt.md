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

sample_id: n080. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n039-d000", "hypothesis": "For target_lag_days <= 28, the latest released weekly admission is the strongest short-horizon signal because admissions are highly autocorrelated and the recent level can change rapidly. Replacing the 4-week mean with the last observation should reduce error on the 28 short-lag validation origins and lower aggregate MAE.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. If n == 0, write 0. Compute last_date = dates[-1] and target_lag_days = (target_end_date - last_date).days. If target_lag_days <= 28, prediction = admissions[-1]. If target_lag_days > 28, use the parent harmonic: with t = 0..n-1 fit least squares to X = [1, sin(2*pi*t/52), cos(2*pi*t/52), sin(4*pi*t/52), cos(4*pi*t/52)] using only released rows, then predict at t_target = (target_end_date - dates[0]).days/7. If n < 10 or prediction is non-finite, fall back to the nearest date to target_end_date - 364 days; if that nearest gap > 14, use the mean of rows in the target month of target_year - 1; if no rows in that month, use the overall mean; if n == 0, use 0. Clip to nonnegative and ensure finite.", "rationale": "The fixed short_lag case has last row 2024-11-09=142 while the parent's 4-week mean of 70, 130, 89, and 142 is 107.75, and ancestor n008 has lower aggregate MAE 516.03 than the parent's 864.22.", "title": "Short-lag latest-observation persistence", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09"], "expected": "target_lag_days from 2024-11-09 to 2024-11-23 is 14, so the <=28 branch fires and prediction equals the 2024-11-09 admissions value 142."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 864.2195004319723. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Harmonic seasonal forecasting for weekly California influenza hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observed_date).days
- If target_lag_days <= 28: forecast = mean of the last 4 observations (parent's short-lag logic).
- If target_lag_days > 28: fit a parametric harmonic regression (annual + semi-annual sinusoids,
  no linear trend) on all available history using least squares.
  Design matrix: [1, sin(2*pi*t/52), cos(2*pi*t/52), sin(4*pi*t/52), cos(4*pi*t/52)]
  where t = 0, 1, 2, ..., n-1 for sorted observations.
  Forecast at t_target = (target_end_date - dates[0]).days / 7.
  Rationale: a parametric seasonal fit averages over all in-season and off-season
  observations, smoothing out week-to-week noise in the seasonal estimate, which
  is more robust than a single-point seasonal naive on long-lag origins.
- Fallback: if n < 10, lstsq fails, or prediction is non-finite, use the parent's
  seasonal-naive logic (closest observation to target_end_date - 364 days).
- Forecast is clipped to nonnegative.

Applicability: Designed for the observed validation regime where 28 origins
have ~14-day lag and 7 origins have 161-203 day lag. The harmonic model
is expected to reduce MAE on the 7 long-lag origins by being less sensitive
to a single anomalous same-week-last-year observation.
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

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    last_observed_date = dates[-1]
    target_lag_days = (target_end_date - last_observed_date).days

    if target_lag_days <= 28:
        # Short lag: mean of last 4 observations (or all if fewer)
        k = min(4, n)
        prediction = float(np.mean(y[-k:]))
    else:
        # Long lag: parametric harmonic regression
        prediction = None
        if n >= 10:
            try:
                t = np.arange(n, dtype=float)
                omega1 = 2.0 * np.pi / 52.0
                omega2 = 4.0 * np.pi / 52.0
                X = np.column_stack(
                    [
                        np.ones(n),
                        np.sin(omega1 * t),
                        np.cos(omega1 * t),
                        np.sin(omega2 * t),
                        np.cos(omega2 * t),
                    ]
                )
                coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
                b0, b1, b2, b3, b4 = coeffs

                t_target = (target_end_date - dates[0]).days / 7.0
                prediction = (
                    b0
                    + b1 * np.sin(omega1 * t_target)
                    + b2 * np.cos(omega1 * t_target)
                    + b3 * np.sin(omega2 * t_target)
                    + b4 * np.cos(omega2 * t_target)
                )

                if not np.isfinite(prediction):
                    prediction = None
            except np.linalg.LinAlgError:
                prediction = None

        # Fallback: parent's seasonal-naive logic
        if prediction is None:
            target_minus_52w = target_end_date - pd.Timedelta(days=364)
            date_diffs = np.abs((dates - target_minus_52w).days).values
            idx = int(np.argmin(date_diffs))

            if date_diffs[idx] <= 14:
                prediction = float(y[idx])
            else:
                target_month = target_end_date.month
                target_year = target_end_date.year
                mask = (df["date"].dt.month == target_month) & (
                    df["date"].dt.year == target_year - 1
                )
                if mask.any():
                    prediction = float(y[mask.values].mean())
                else:
                    prediction = float(np.mean(y))

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = float(np.mean(y))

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
