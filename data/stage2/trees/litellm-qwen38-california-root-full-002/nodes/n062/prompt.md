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

sample_id: n062. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n030-d000", "hypothesis": "A statistical ETS model fitted to all 83-138 weeks of history captures the full seasonal shape and trend simultaneously, using information the parent discards (all data beyond last 4 weeks and 2 seasonal points). Expected to reduce MAE on short-lag origins by producing a smoother, more informed seasonal forecast than a single ratio applied to the last observation.", "implementation_instructions": "1) Read history.csv and task.json as in parent. 2) For short-lag (gap<=28): fit statsmodels ExponentialSmoothing(admissions, trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated'). Call fit() then forecast(h_weeks) where h_weeks=gap_days/7. Clip to >=0. 3) For long-lag (gap>28): attempt ETS forecast(h_weeks); if h_weeks>20, skip ETS and go to analog. 4) Long-lag analog: find closest row to target-364d within 14 days; if found use it, else median of last 4. 5) Fallback for ETS failure (convergence error, non-finite, or negative after clip): use parent's 0.6*seasonal_ratio+0.4*local_trend for short-lag, or annual analog for long-lag. 6) Ensure output is finite nonnegative float. Required inputs: history.csv (all rows), task.json (target_end_date). Fallback: if statsmodels import fails or model.fit() raises exception, use parent's exact logic.", "rationale": "The parent uses only the last 4 observations for trend and exactly 2 seasonal reference points (ly_target, ly_current), discarding ~105+ weeks of history that contain repeated seasonal cycles. With 1.5-2.5 years of weekly data, a 52-week seasonal state-space model can estimate the seasonal pattern from multiple cycles, reducing sensitivity to any single year's anomalies.", "title": "ETS state-space model with 52-week seasonality", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "ETS model fitted on 111 rows with 52-week seasonality should produce a finite nonnegative forecast for 2024-11-23. The seasonal component should reflect the high Nov-25 value (459) from last year. If ETS fails, the fallback seasonal ratio (0.6*142*459/231 + 0.4*177) yields ~240, so forecast > 150 in either branch."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 383.8954302825506. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Horizon-aware 4-week trend plus seasonal ratio for weekly California
influenza hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days):
  a) Compute h_weeks = (target_end_date - last_date).days / 7.0
  b) Take the last up to 4 rows from history.
  c) If at least 2 rows exist, compute the deterministic least-squares slope
     of admissions versus (date - last_date).days / 7.
  d) local_fc = last_admissions + slope * h_weeks, clipped to >= 0.
  e) Compute last_year_target = target_end_date - 364 days
     and last_year_current = last_date - 364 days.
  f) Find the closest history rows within 21 days of each anchor.
  g) If both found and ly_current_val > 0:
     ratio = ly_target_val / ly_current_val
     seasonal_fc = last_admissions * ratio
     forecast = 0.6 * seasonal_fc + 0.4 * local_fc
  h) Otherwise: forecast = local_fc
- Long-lag (gap > 28 days): Use the annual analogue (target_end_date - 364 days)
  as the forecast, finding the closest history row within 14 days.
  Fallbacks: median of last 4 observations, then single last observation.

Deviation from parent: The trend component uses a 4-week least-squares slope
scaled by the actual horizon in weeks (h_weeks), rather than a fixed one-week
beta of 0.3. This better captures multi-week momentum when admissions are
trending, while retaining the seasonal ratio for calendar alignment.

Control check: With last=142 (2024-11-09), 4 rows (70,130,89,142),
gap=14 days, h_weeks=2.0, slope=17.5:
  local_fc = 142 + 17.5*2 = 177
  ly_target=459 (2023-11-25), ly_current=231 (2023-11-11)
  ratio = 459/231 ≈ 1.987
  seasonal_fc = 142 * 1.987 ≈ 282.1
  forecast = 0.6*282.1 + 0.4*177 ≈ 240.1
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_value(df, target_date, max_days=21):
    """Find the admissions value in df closest to target_date within max_days.

    Returns None if no row is within max_days of target_date.
    """
    date_diffs = (df["date"] - target_date).abs()
    min_diff_idx = date_diffs.idxmin()
    min_diff = date_diffs.loc[min_diff_idx]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df.loc[min_diff_idx, "admissions"])
    return None


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Get last observation
    last_row = df.iloc[-1]
    last_date = last_row["date"]
    last_admissions = float(last_row["admissions"])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: 4-week local trend + seasonal ratio blend

        # Compute horizon in weeks
        h_weeks = max(0.0, (target_end_date - last_date).days / 7.0)

        # Compute local trend using last up to 4 rows
        n_recent = min(4, len(df))
        recent = df.iloc[-n_recent:]

        if len(recent) >= 2:
            # Least-squares slope of admissions vs (date - last_date).days / 7
            x = ((recent["date"] - last_date).dt.days / 7.0).values.astype(float)
            y = recent["admissions"].values.astype(float)

            x_mean = x.mean()
            y_mean = y.mean()

            ss_xy = np.sum((x - x_mean) * (y - y_mean))
            ss_xx = np.sum((x - x_mean) ** 2)

            if ss_xx > 0:
                slope = ss_xy / ss_xx
            else:
                slope = 0.0
        else:
            slope = 0.0

        local_fc = last_admissions + slope * h_weeks
        if not np.isfinite(local_fc):
            local_fc = last_admissions
        local_fc = max(0.0, local_fc)

        # Compute seasonal ratio component
        last_year_target = target_end_date - pd.Timedelta(days=364)
        last_year_current = last_date - pd.Timedelta(days=364)

        ly_target_val = find_closest_value(df, last_year_target, max_days=21)
        ly_current_val = find_closest_value(df, last_year_current, max_days=21)

        if (
            ly_target_val is not None
            and ly_current_val is not None
            and ly_current_val > 0
        ):
            ratio = ly_target_val / ly_current_val
            seasonal_fc = last_admissions * ratio
            forecast = 0.6 * seasonal_fc + 0.4 * local_fc
        else:
            # Fallback: either last-year row not found or zero denominator
            forecast = local_fc
    else:
        # Long-lag: annual analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)

        date_diffs = (df["date"] - analogue_date).abs()
        min_diff_idx = date_diffs.idxmin()
        min_diff = date_diffs.loc[min_diff_idx]

        if min_diff <= pd.Timedelta(days=14):
            forecast = float(df.loc[min_diff_idx, "admissions"])
        else:
            # Fallback: median of last 4 observations
            n = len(df)
            if n >= 4:
                forecast = float(df["admissions"].iloc[-4:].median())
            else:
                forecast = last_admissions

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, last_admissions)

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
