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

sample_id: n062. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n030-d000", "hypothesis": "In short-lag (≤30 days), the local 4-week trend captures momentum that the pure multiplicative ratio misses; in long-lag (>30 days), trend extrapolation over 20+ weeks is unreliable and SWLY should dominate. Blending with lag-dependent weights (0.4 SWLY / 0.6 trend for short-lag; 0.8 SWLY / 0.2 trend for long-lag) should outperform the parent's uniform multiplicative ratio, which amplifies errors in long-lag and ignores local momentum in short-lag.", "implementation_instructions": "1. Read ./input/history.csv (parse date column) and ./input/task.json (target_end_date). 2. Compute swly_date = target_end_date - 364 days. Find the row in history with date closest to swly_date within ±7 days. If found, swly = float(admissions at that row); else swly = None. 3. Compute trend: take last min(4, n) observations. Fit y = a + b*x where x = 0,1,...,n-1 using ordinary least squares. weeks_ahead = (target_end_date - last_obs_date).days / 7.0. trend = max(0.0, a + b*(n-1+weeks_ahead)). If n < 3, trend = last observation value. 4. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days <= 30: w_swly = 0.4, w_trend = 0.6. Else: w_swly = 0.8, w_trend = 0.2. 5. If swly is not None: forecast = w_swly * swly + w_trend * trend. Else: forecast = trend. 6. Clamp forecast = max(0.0, forecast). 7. Write {\"prediction\": forecast} to ./working/prediction.json. Fallback: if history has fewer than 2 rows, forecast = 0.0.", "rationale": "Ancestor n014 (MAE 233.85) used a fixed 50/50 additive blend of SWLY and 4-week trend, significantly outperforming parent n030 (MAE 438.50) which replaced the blend with a multiplicative YoY ratio. The 28 short-lag origins dominate the score. The short_lag case shows a clear upward ramp (2→34 over 6 weeks); the 4-week trend extrapolates to ~55 while SWLY is 102. The parent's ratio approach would give ~61 (102×0.6), underweighting the strong local momentum signal.", "title": "Lag-adaptive additive blend of SWLY and 4-week trend", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2024-11-02"], "expected": "Lag = 14 days ≤ 30, so weights are 0.4/0.6. Last 4 obs (5,12,27,34) give trend = 55.2. SWLY at 2023-11-25 = 102. Forecast = 0.4×102 + 0.6×55.2 = 73.92."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 438.4956163930853. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal Ratio (YoY Scale Factor) for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Compute swly_target_date = target_end_date - 364 days. Find the row in history
     closest to swly_target_date within ±7 days. If found, swly_target = its admissions.
  2. For each of the last min(4, n) observations, compute its swly_date = obs_date - 364 days.
     Find the closest row in history within ±7 days. If found and that row's admissions > 0,
     record ratio = obs_admissions / swly_admissions.
  3. If swly_target is not None and at least 2 valid ratios exist:
     scale = median(ratios); forecast = swly_target * scale.
  4. If swly_target is not None but fewer than 2 valid ratios:
     forecast = swly_target.
  5. If swly_target is None: fall back to 4-week linear trend extrapolation
     (fit y=a+bx on last min(4,n) points, extrapolate to target_end_date, clamp ≥0).
  6. Clamp final forecast to ≥ 0.

Applicability:
  - In short-lag regimes (recent observations available), the YoY ratio captures
    year-over-year intensity shifts directly. If the current season is running at
    63% of last year's pace, the target week should also be at ~63% of its SWLY.
  - In long-lag regimes (spring-to-winter gap), recent observations are in a different
    season, so their SWLY counterparts may not exist or may be in the same season
    (spring-to-spring), giving a stable ratio.
  - When fewer than 2 valid ratios exist (e.g., history too short for SWLY lookups),
    falls back to raw SWLY value.

Deviation from parent:
  - Replaces the additive 50/50 blend (0.5*SWLY + 0.5*trend) with a multiplicative
    seasonal ratio approach. The ratio method directly encodes the proportional
    relationship between current and prior year intensity, which is more natural
    for seasonal phenomena like influenza.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(history_dates, target_date, tolerance_days=7):
    """Find the index in history_dates closest to target_date within tolerance."""
    diffs = (history_dates - target_date).abs()
    idx = diffs.idxmin()
    if diffs.loc[idx] <= pd.Timedelta(days=tolerance_days):
        return idx
    return None


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    n = len(history)
    history_dates = history["date"]

    # Step 1: Find SWLY target value
    swly_target_date = target_end_date - pd.Timedelta(days=364)
    swly_idx = find_closest(history_dates, swly_target_date)

    if swly_idx is not None:
        swly_target = float(history["admissions"].iloc[swly_idx])
    else:
        swly_target = None

    # Step 2: Compute ratios from recent observations
    n_recent = min(4, n)
    recent = history.iloc[-n_recent:]
    ratios = []

    for i in range(n_recent):
        obs_date = recent["date"].iloc[i]
        obs_admissions = float(recent["admissions"].iloc[i])
        obs_swly_date = obs_date - pd.Timedelta(days=364)
        obs_swly_idx = find_closest(history_dates, obs_swly_date)

        if obs_swly_idx is not None:
            swly_admissions = float(history["admissions"].iloc[obs_swly_idx])
            if swly_admissions > 0:
                ratios.append(obs_admissions / swly_admissions)

    # Step 3-5: Determine forecast
    if swly_target is not None:
        if len(ratios) >= 2:
            scale = float(np.median(ratios))
            forecast = swly_target * scale
        else:
            forecast = swly_target
    else:
        # Fallback: 4-week linear trend extrapolation
        if n < 3:
            forecast = float(history["admissions"].iloc[-1])
        else:
            y = recent["admissions"].values.astype(float)
            x = np.arange(n_recent, dtype=float)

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

            weeks_ahead = (target_end_date - recent["date"].iloc[-1]).days / 7.0
            forecast = a + b * (n_recent - 1 + weeks_ahead)

    # Step 6: Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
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
