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

sample_id: n022. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n010-d000", "hypothesis": "A statsmodels ETS model with multiplicative seasonality (52-week period) and damped trend captures the joint level-trend-seasonal structure using all available history, reducing sensitivity to individual noisy observations compared to the parent's 6-point linear trend plus single-anchor seasonal ratio. During season onset (high variance in recent values), the smooth seasonal profile and damped trend should produce more stable 2-week-ahead forecasts.", "implementation_instructions": "1. Load history.csv, sort by date. Compute gap_days = (target_end_date - last_date).days.\n2. If gap_days <= 28 (short-lag branch):\n   a. If n >= 104 (at least 2 full 52-week seasons): fit statsmodels.tsa.statespace.exponential_smoothing.ETS with trend='add', seasonal='mul', seasonal_periods=52, damped_trend=True, initialization_method='mle'. Forecast steps = round(gap_days/7). Extract the point forecast.\n   b. If n < 104 or ETS raises an exception: fall back to parent's mechanism (seasonal ratio + 6-point linear trend, 50/50 blend).\n   c. Clamp: prediction = max(0, forecast).\n3. If gap_days > 28 (long-lag branch): use parent's seasonal naive (value closest to target_end_date - 364 days).\n4. Write {'prediction': prediction} to ./working/prediction.json.\n\nFallback details: If ETS convergence fails (check result.converged or catch exception), use the parent's short-lag formula. If fewer than 3 observations, use last_val directly. Ensure all values are finite; if NaN/Inf, fall back to last_val.", "rationale": "In the short_lag case, the last 6 values are 7, 0, 5, 7, 15, 55 showing high variance typical of season onset. The parent's linear trend on these 6 points is noisy, and the seasonal ratio uses only one anchor (2023-11-25=178). ETS uses all 111 rows to estimate a smooth 52-week seasonal profile and a damped trend, which should better reflect the expected seasonal peak level.", "title": "Multiplicative ETS for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"], "expected": "Enters short-lag branch (gap=14<=28, n=111>=104 so ETS is used). Prediction is finite, nonnegative, and exceeds 55 (last observed value) because the damped trend is upward and the multiplicative seasonal component for late November is at its annual peak."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 278.76921646984357. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Trend-blended seasonal ratio forecast for weekly NY influenza admissions.

Mechanism:
  - If gap_days <= 28 (short-lag branch):
    1. Compute seasonal_ratio_pred: find observation closest to target_end_date - 364 days
       (seasonal_val), find observation closest to last_date - 364 days (recent_last_year),
       prediction = seasonal_val * last_val / recent_last_year (persistence fallback if
       recent_last_year == 0).
    2. Compute trend_pred: fit OLS linear regression on the last min(6, n) observations
       (admissions vs. 0-based week index), extrapolate to index = (k-1) + gap_days/7.
       Clamp to max(0, trend_pred).
    3. prediction = 0.5 * seasonal_ratio_pred + 0.5 * trend_pred.
    4. If fewer than 3 observations available, skip trend and use seasonal_ratio_pred alone.
  - If gap_days > 28 (long-lag branch): seasonal naive (value closest to target_end_date - 364 days).
  - Final clamp: max(0, prediction).

Applicability:
  - Short gaps: The seasonal ratio captures proportional year-over-year shape, while the
    linear trend captures recent momentum (acceleration/deceleration) that the ratio alone
    discards. The 50/50 blend is conservative and avoids overreacting to noisy short trends.
  - Long gaps: The last observation is from a different seasonal phase, so we anchor to
    the same calendar period last year (seasonal naive).

Deviation from plan: None. The implementation follows the direction exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # --- Seasonal ratio component ---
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

        # --- Trend component ---
        n = len(df)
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
            # Fallback: fewer than 3 observations, use seasonal ratio alone
            prediction = seasonal_ratio_pred
    else:
        # --- Long-lag branch: seasonal naive ---
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        prediction = float(df["admissions"].iloc[idx])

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
