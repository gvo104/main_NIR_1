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

sample_id: n047. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n022-d001", "hypothesis": "Multiplicative seasonality requires strictly positive data, forcing a +1 offset that distorts the seasonal structure when values are near zero (e.g. 2024-10-12=0 becomes 1, inflating the multiplicative seasonal factor for that week). Switching to additive seasonality eliminates the offset, giving cleaner seasonal estimates and potentially lower MAE in the short-lag branch where low-admission weeks dominate.", "implementation_instructions": "1. Import: from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing.\n2. In the short-lag branch (gap<=28, n>=104): fit ExponentialSmoothing(series, trend='add', seasonal='add', seasonal_periods=52, damped_trend=True, initialization_method='mle'). No offset needed.\n3. Forecast steps = max(1, round(gap_days/7)). Take the last value from result.forecast(steps).\n4. If not result.converged or forecast is non-finite: fall back to parent_short_lag (seasonal ratio + 6-point linear trend, 50/50 blend).\n5. Long-lag branch (gap>28): seasonal naive (observation closest to target_end_date - 364 days).\n6. Final clamp: max(0, prediction); non-finite falls back to last_val.\n7. Required inputs: ./input/history.csv, ./input/task.json. No new dependencies beyond statsmodels already available.", "rationale": "The short_lag case has recent values of 7, 0, 5, 7, 15, 55 — many near zero. With multiplicative seasonality and +1 offset, the zero week becomes 1/last_year_value in the seasonal factor, creating an artificial dip. Additive seasonality handles zeros naturally without distortion.", "title": "Additive seasonality ETS to avoid zero-offset hack", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-10-12", "2023-11-25"], "expected": "n=111>=104 triggers ETS branch with additive seasonality; no offset applied; prediction is a finite nonnegative number (either the ETS 2-step-ahead forecast or the fallback trend-blended seasonal ratio)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent failure

Failure category: execution.

- Traceback (most recent call last):
  File "/workspace/.stage0-773e54c9aaa84d42ad69c4d3953315e3.py", line 32, in <module>
    from statsmodels.tsa.statespace.exponential_smoothing import ETS
ImportError: cannot import name 'ETS' from 'statsmodels.tsa.statespace.exponential_smoothing' (/usr/local/lib/python3.12/site-packages/statsmodels/tsa/statespace/exponential_smoothing.py)

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-e34bcd2bd2dd4b5584131f888744a576.py", line 32, in <module>
    from statsmodels.tsa.statespace.exponential_smoothing import ETS
ImportError: cannot import name 'ETS' from 'statsmodels.tsa.statespace.exponential_smoothing' (/usr/local/lib/python3.12/site-packages/statsmodels/tsa/statespace/exponential_smoothing.py)

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-875c7eae08af47019db8e676f6fd69a5.py", line 32, in <module>
    from statsmodels.tsa.statespace.exponential_smoothing import ETS
ImportError: cannot import name 'ETS' from 'statsmodels.tsa.statespace.exponential_smoothing' (/usr/local/lib/python3.12/site-packages/statsmodels/tsa/statespace/exponential_smoothing.py)

Container exited with status 1.

Repair the selected parent while preserving the required interface.

# Selected parent implementation

```python
"""
Multiplicative ETS forecast for weekly NY influenza admissions.

Mechanism:
  - If gap_days <= 28 (short-lag branch):
    a. If n >= 104 (at least 2 full 52-week seasons): fit statsmodels ETS with
       trend='add', seasonal='mul', seasonal_periods=52, damped_trend=True,
       initialization_method='mle'. A +1.0 offset is added to all observations
       to ensure strict positivity (required for multiplicative seasonality).
       Forecast steps = max(1, round(gap_days/7)). The offset is subtracted
       from the forecast.
    b. If n < 104 or ETS fails (exception or non-convergence or non-finite
       forecast): fall back to parent's mechanism (seasonal ratio + 6-point
       linear trend, 50/50 blend).
    c. Clamp: prediction = max(0, forecast).
  - If gap_days > 28 (long-lag branch): seasonal naive (value closest to
    target_end_date - 364 days).
  - Final clamp: max(0, prediction). Non-finite values fall back to last_val.

Deviation from plan: Added a +1.0 offset to all observations before fitting ETS
to handle zero values. Multiplicative seasonality in statsmodels ETS can produce
non-finite results or fail to converge when observations contain zeros (as seen
in the control input with a 0 on 2024-10-12). The offset is subtracted from the
forecast before clamping. This is a standard technique for ETS with multiplicative
seasonality when zeros are present in the data.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.exponential_smoothing import ETS


def parent_short_lag(df, target_end_date, last_date, last_val, gap_days):
    """Parent's short-lag mechanism: seasonal ratio + 6-point linear trend, 50/50 blend."""
    n = len(df)

    # Seasonal ratio component
    target_last_year = target_end_date - pd.Timedelta(days=364)
    diffs_seasonal = (df["date"] - target_last_year).abs()
    idx_seasonal = diffs_seasonal.idxmin()
    seasonal_val = float(df["admissions"].iloc[idx_seasonal])

    last_obs_last_year = last_date - pd.Timedelta(days=364)
    diffs_recent = (df["date"] - last_obs_last_year).abs()
    idx_recent = diffs_recent.idxmin()
    recent_last_year = float(df["admissions"].iloc[idx_recent])

    if recent_last_year > 0:
        ratio = last_val / recent_last_year
        seasonal_ratio_pred = seasonal_val * ratio
    else:
        seasonal_ratio_pred = last_val

    # Trend component
    if n >= 3:
        k = min(6, n)
        recent = df["admissions"].iloc[-k:].values.astype(float)
        x = np.arange(k, dtype=float)

        x_mean = x.mean()
        y_mean = recent.mean()
        Sxx = np.sum((x - x_mean) ** 2)
        Sxy = np.sum((x - x_mean) * (recent - y_mean))

        if Sxx > 0:
            slope = Sxy / Sxx
            intercept = y_mean - slope * x_mean
            target_idx = (k - 1) + gap_days / 7.0
            trend_pred = intercept + slope * target_idx
        else:
            trend_pred = recent[-1]

        trend_pred = max(0.0, trend_pred)
        prediction = 0.5 * seasonal_ratio_pred + 0.5 * trend_pred
    else:
        prediction = seasonal_ratio_pred

    return prediction


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])
    n = len(df)

    gap_days = (target_end_date - last_date).days

    if gap_days <= 0:
        # Target is at or before last observation; use last value
        prediction = last_val
    elif gap_days <= 28:
        # Short-lag branch
        if n >= 104:
            # Try ETS with multiplicative seasonality
            try:
                offset = 1.0
                series = df["admissions"].values.astype(float) + offset

                model = ETS(
                    series,
                    trend="add",
                    seasonal="mul",
                    seasonal_periods=52,
                    damped_trend=True,
                    initialization_method="mle",
                )
                result = model.fit(disp=False)

                if result.converged:
                    steps = max(1, round(gap_days / 7.0))
                    forecast = result.forecast(steps)
                    prediction = float(forecast[-1]) - offset
                    if not np.isfinite(prediction):
                        prediction = parent_short_lag(
                            df, target_end_date, last_date, last_val, gap_days
                        )
                else:
                    prediction = parent_short_lag(
                        df, target_end_date, last_date, last_val, gap_days
                    )
            except Exception:
                prediction = parent_short_lag(
                    df, target_end_date, last_date, last_val, gap_days
                )
        else:
            # Not enough data for ETS, use parent's mechanism
            prediction = parent_short_lag(
                df, target_end_date, last_date, last_val, gap_days
            )
    else:
        # Long-lag branch: seasonal naive
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        prediction = float(df["admissions"].iloc[idx])

    # Final validation and clamping
    if not np.isfinite(prediction):
        prediction = last_val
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
