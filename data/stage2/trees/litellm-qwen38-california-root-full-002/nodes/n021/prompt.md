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

sample_id: n021. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n009-d001", "hypothesis": "The year-over-year ratio of admissions at the target's seasonal position versus the last observation's seasonal position captures the actual seasonal trajectory (acceleration or deceleration) better than a linear trend or flat persistence. When the ratio exceeds 1 (rising season), the forecast scales up from the current level; when below 1 (declining season), it scales down. Expected to outperform persistence specifically when the seasonal ratio deviates meaningfully from 1.", "implementation_instructions": "Read history.csv and task.json. Compute gap_days. If gap_days <= 28 and n >= 3: (1) Find observation closest to (target_end_date - 364 days) within 14 days; call its value A. (2) Find observation closest to (last_obs_date - 364 days) within 14 days; call its value B. (3) If both A and B are found and B > 0: forecast = last_obs * (A / B). (4) Fallback: if either A or B is not found (no observation within 14 days) or B == 0, use persistence (last observation value). If gap_days > 28 or n < 3: use the parent's long-gap blend logic unchanged. Clip to nonnegative, ensure finite, write to prediction.json.", "rationale": "The parent's damped trend assumes a constant (geometrically decaying) rate of change, but flu admissions typically accelerate then plateau then decline within a season; the year-over-year ratio directly encodes the shape of the seasonal curve at the current point, which is information the linear trend discards.", "title": "Seasonal Ratio Scaling for Short-Gap", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "Forecast equals 142 * (459/231) approximately 282.2, since A=459 (2023-11-25, 2 days from target-364=2023-11-23) and B=231 (2023-11-11, 2 days from last_obs-364=2023-11-09), ratio>1 so forecast exceeds last observation."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 551.2821632653062. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Damped Trend with Seasonal-Analogue Blend for weekly California influenza
hospital admissions.

Mechanism:
- Short-gap case (gap_days <= 28, n >= 3): Fit OLS linear trend to the last
  min(6, n) observations. Use a damped trend (phi=0.7) to extrapolate to
  the target date. The damped trend formula is:
    forecast = level + b * phi * (1 - phi^h) / (1 - phi)
  where level is the fitted value at the last observation, b is the OLS slope,
  and h = gap_days / 7.0. This captures upward momentum during the rising
  phase of flu season while damping the trend to avoid over-extrapolation.

- Long-gap case (gap_days > 28 or n < 3): Blend the annual-analogue
  observation (closest date to target_end_date - 364 days within 14 days)
  50/50 with the mean of all same-calendar-month observations across all
  available years in history. This smooths noise in the single analogue
  point and provides a more stable long-range seasonal estimate.

  If fewer than 2 same-month rows exist, the blend reduces to the analogue
  alone (seasonal_mean = analogue). If no annual analogue is within 14 days,
  the analogue is set to the mean of the last 4 observations.

The forecast is clipped to be nonnegative and finite.

Deviation from parent: The parent used a simple (undamped) linear trend for
the short-gap case. This implementation uses a damped trend (phi=0.7) as
specified by the direction. The long-gap fallback is replaced with the
50/50 blend of annual analogue and multi-year seasonal month mean.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"
    output_path = "./working/prediction.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    os.makedirs("./working", exist_ok=True)

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days
    n = len(df)

    if gap_days <= 28 and n >= 3:
        # Damped trend on last min(6, n) observations
        k = min(6, n)
        recent = df.iloc[-k:]
        y = recent["admissions"].values.astype(float)
        x = np.arange(k, dtype=float)

        x_mean = x.mean()
        y_mean = y.mean()
        Sxx = np.sum((x - x_mean) ** 2)
        Sxy = np.sum((x - x_mean) * (y - y_mean))

        if Sxx == 0:
            b = 0.0
            a = y_mean
        else:
            b = Sxy / Sxx
            a = y_mean - b * x_mean

        # Level at the last observation
        level = a + b * (k - 1)

        # Damped trend extrapolation
        phi = 0.7
        h = max(0.0, gap_days) / 7.0

        if abs(phi - 1.0) < 1e-10:
            trend_component = b * h
        else:
            trend_component = b * phi * (1.0 - phi**h) / (1.0 - phi)

        forecast = level + trend_component
    else:
        # Long-gap: blend annual analogue with multi-year seasonal mean

        # Step 1: Find annual analogue (closest to target_end_date - 364 days)
        target_minus_364 = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_minus_364).abs()
        idx = diffs.idxmin()
        min_diff = diffs.loc[idx]

        if min_diff <= pd.Timedelta(days=14):
            analogue = float(df["admissions"].iloc[idx])
        else:
            # No close annual analogue; use mean of last 4 observations
            k = min(4, n)
            analogue = float(df["admissions"].iloc[-k:].mean())

        # Step 2: Find same-calendar-month observations
        target_month = target_end_date.month
        same_month_mask = df["date"].dt.month == target_month
        same_month_rows = df[same_month_mask]

        # Step 3: Compute seasonal mean or fall back to analogue
        if len(same_month_rows) >= 2:
            seasonal_mean = float(same_month_rows["admissions"].mean())
        else:
            # Fewer than 2 same-month rows: seasonal_mean = analogue
            seasonal_mean = analogue

        # Step 4: Blend 50/50
        forecast = 0.5 * analogue + 0.5 * seasonal_mean

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    prediction = {"prediction": float(forecast)}
    with open(output_path, "w") as f:
        json.dump(prediction, f)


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
