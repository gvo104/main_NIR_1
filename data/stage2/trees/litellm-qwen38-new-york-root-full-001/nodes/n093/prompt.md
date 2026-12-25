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

sample_id: n093. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n045-d001", "hypothesis": "For long-lag origins (n<104, 161–203 day gap), the last observation sits on the declining tail of the previous season. The single-week ratio (e.g., 163/37≈4.4) is highly sensitive to exact week placement on the tail. Using the ratio of the most recent season's peak to the prior season's peak provides a more stable intensity scaling factor, reducing variance in the 7 long-lag forecasts.", "implementation_instructions": "1. Read ./input/task.json and ./input/history.csv, sort by date.\n2. If n == 0: prediction = 0.\n3. If n >= 104: Use parent's Holt-Winters (trend='add', seasonal='add', period=52) as-is.\n4. If n < 104 (peak-ratio fallback):\n   a. peak_recent = max(admissions[-52:]) if n >= 52, else max(admissions).\n   b. peak_prior = max(admissions[:-52]) if n > 52, else 0.\n   c. S_target = admissions value at row closest to (target_end_date - 364 days).\n   d. If peak_prior > 0: prediction = S_target * (peak_recent / peak_prior).\n   e. Else (peak_prior == 0 or n < 52): fall back to parent's single-week ratio (S_target * last_value / S_recent, with S_recent==0 guard).\n5. Clamp to max(0, value). Write to ./working/prediction.json.\nRequired inputs: history.csv, task.json. Fallback: single-week ratio if peak_prior is zero or history too short for two windows.", "rationale": "In the long_lag case, last_value=163 (2024-04-27) is the declining tail of the 2023-24 season while S_recent=37 (2023-04-29) is the tail of 2022-23. The ratio 163/37≈4.4 inflates the forecast to ~542. The visible peak of 411 (2024-04-06) is a more stable seasonal intensity indicator less sensitive to exact timing.", "title": "Peak-ratio seasonal scaling for long-lag fallback", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-06", "2024-04-27", "2023-11-18"], "expected": "Prediction computed as S_target(123) * (peak_recent / peak_prior) where peak_recent is max of last 52 rows (>=411) and peak_prior is max of first 31 rows; result differs from parent's 123*(163/37)≈542 and is finite, nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 324.2755543803684. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Holt-Winters exponential smoothing for weekly NY flu admissions forecasting.

Mechanism:
- When n >= 104 (at least 2 full seasons): Use statsmodels Holt-Winters
  (ExponentialSmoothing) with additive trend and additive seasonality
  (period=52). This learns the full 52-week seasonal profile, level, and
  trend from all available history, capturing interannual shape shifts
  that a single-point ratio cannot.
  Forecast horizon = (target_end_date - last_date).days // 7 weeks.
  prediction = max(0, forecast value at the target horizon).

- When n < 104 (insufficient for 2 full seasons): Fall back to single-week
  seasonal ratio: S_target * (last_value / S_recent), where S_target is
  the observation closest to target_end_date - 364 days and S_recent is
  the observation closest to last_date - 364 days. If S_recent == 0,
  fall back to S_target.

Fallbacks:
- Empty history: prediction = 0.
- If ExponentialSmoothing raises an exception: fall back to single-week ratio.
- Prediction clamped to >= 0.

Applicability: Most useful when the seasonal shape or peak timing shifts
year-over-year, which a single-point ratio cannot capture. The full seasonal
profile learned by Holt-Winters provides a more robust forecast when the
flu season's temporal structure changes between years.
"""

import json
import os

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def seasonal_ratio_fallback(df, target_end_date):
    """Single-week seasonal ratio fallback."""
    n = len(df)
    if n == 0:
        return 0.0

    last_date = df["date"].iloc[-1]
    last_value = float(df["admissions"].iloc[-1])

    # S_target: admissions of row closest to target_end_date - 364 days
    target_last_year = target_end_date - pd.Timedelta(days=364)
    diffs_target = (df["date"] - target_last_year).abs()
    idx_target = diffs_target.idxmin()
    S_target = float(df["admissions"].iloc[idx_target])

    # S_recent: admissions of row closest to last_date - 364 days
    recent_last_year = last_date - pd.Timedelta(days=364)
    diffs_recent = (df["date"] - recent_last_year).abs()
    idx_recent = diffs_recent.idxmin()
    S_recent = float(df["admissions"].iloc[idx_recent])

    if S_recent > 0:
        prediction = S_target * (last_value / S_recent)
    else:
        prediction = S_target

    return max(0.0, prediction)


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    elif n < 104:
        # Insufficient for 2 full seasons: use seasonal ratio fallback
        prediction = seasonal_ratio_fallback(df, target_end_date)
    else:
        # Holt-Winters path
        try:
            series = df["admissions"].astype(float).values

            # Compute forecast steps from last observation to target
            last_date = df["date"].iloc[-1]
            forecast_steps = (target_end_date - last_date).days // 7

            if forecast_steps <= 0:
                # Target is at or before last observation (safety)
                prediction = float(series[-1])
            else:
                model = ExponentialSmoothing(
                    series,
                    trend="add",
                    seasonal="add",
                    seasonal_periods=52,
                    initialization_method="estimated",
                )
                fitted = model.fit()
                forecast = fitted.forecast(forecast_steps)
                prediction = float(forecast[-1])
        except Exception:
            # Fallback to seasonal ratio
            prediction = seasonal_ratio_fallback(df, target_end_date)

    # Clamp to nonnegative
    prediction = max(0.0, float(prediction))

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
