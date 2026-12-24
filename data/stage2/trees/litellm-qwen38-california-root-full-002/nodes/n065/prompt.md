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

sample_id: n065. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n031-d001", "hypothesis": "The parent's short-lag branch uses only 4 data points (last 2 for trend, 2 for the seasonal ratio) out of 111 available rows, discarding the rich multi-year seasonal history. A Holt-Winters model with 52-week seasonality uses all data to jointly estimate level, trend, and seasonal factors, producing more stable forecasts that adapt to the full seasonal shape rather than a single volatile week-to-week ratio.", "implementation_instructions": "For short-lag (gap <= 28 days): (1) Parse history.csv into a date-indexed admissions series. (2) If len(series) >= 104 (two full seasonal cycles), fit statsmodels.tsa.holtwinters.ExponentialSmoothing with trend='add', seasonal='mul', seasonal_periods=52, initialization_method='estimated'. (3) Call fit() with deterministic optimization (method='L-BFGS-B'). (4) Forecast h = round(gap_days / 7) periods ahead. (5) Set forecast = fitted result, clip to 0. (6) Fallback: if len(series) < 104, or fitting raises an exception, or result is not finite, fall back to the parent's short-lag logic (0.6 * seasonal_ratio_fc + 0.4 * trend_fc). For long-lag (gap > 28 days): use the raw annual analogue as in Direction 1 (closest row to target-364 within 14 days, else median of last 4). Required inputs: history.csv, task.json. Ensure determinism by fixing random_state where applicable and using L-BFGS-B optimizer.", "rationale": "The parent's seasonal ratio for the short_lag case is 459/231≈1.99, a single week-to-week ratio from last year that is highly sensitive to which exact weeks are matched. With 111 rows spanning over 2 years, the seasonal pattern is well-determined and a proper model should reduce variance in the ratio estimate.", "title": "Holt-Winters weekly seasonal model for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "The Holt-Winters branch is taken (111 rows >= 104 threshold); the model fits successfully and produces a finite nonnegative forecast that differs from the parent's manual blend value of approximately 232.5."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 460.4772424224767. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Bounded current-amplitude adjusted annual analogue for long-lag forecasting
of weekly California influenza hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days): Same as parent - seasonal ratio scaling blended
  with trend.
- Long-lag (gap > 28 days):
  a) Find the annual analogue: target_end_date - 364 days, closest row within
     14 days.
  b) Compute current_anchor = median of last 4 observations (or last if <4).
  c) Find prior_current: closest row to (last_date - 364 days) within 28 days.
  d) If analogue and prior_current both exist and prior_current > 0:
     scale = clip(current_anchor / prior_current, 0.7, 1.5)
     adjusted = analogue * scale
     forecast = 0.75 * adjusted + 0.25 * current_anchor
  e) If prior_current missing or zero: forecast = analogue (or current_anchor
     if analogue also missing).
  f) If analogue missing: fallback to current_anchor.

Rationale: For the seven long-lag origins (161-203 day gaps), the parent uses
only last year's target week and discards current level. When the recent level
is above the same prior-year period, the target-week amplitude is likely
amplified; a bounded multiplicative adjustment of the annual analogue, blended
with the recent median, should reduce systematic under-forecast on elevated
seasons and remains close to the parent when current/prior level ratio is near 1.

Control check: With last=151 (2024-04-27), target=2024-11-16, gap=203 days:
  analogue_date = 2023-11-18, analogue = 360
  current_anchor = median(150, 178, 154, 151) = 152.5
  prior_current_date = 2023-04-29, prior_current = 26
  scale = min(1.5, max(0.7, 152.5/26)) = min(1.5, 5.865) = 1.5
  adjusted = 360 * 1.5 = 540
  forecast = 0.75*540 + 0.25*152.5 = 443.125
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
        # Short-lag: seasonal ratio + trend blend (same as parent)

        # Compute trend component
        if len(df) >= 2:
            prev_admissions = float(df["admissions"].iloc[-2])
            trend_fc = last_admissions + 0.3 * (last_admissions - prev_admissions)
        else:
            trend_fc = last_admissions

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
            forecast = 0.6 * seasonal_fc + 0.4 * trend_fc
        else:
            # Fallback: either last-year row not found or zero denominator
            forecast = trend_fc
    else:
        # Long-lag: bounded current-amplitude adjusted annual analogue

        # Step 1: Find annual analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - analogue_date).abs()
        min_diff_idx = date_diffs.idxmin()
        min_diff = date_diffs.loc[min_diff_idx]

        if min_diff <= pd.Timedelta(days=14):
            analogue = float(df.loc[min_diff_idx, "admissions"])
        else:
            analogue = None

        # Step 2: Compute current_anchor (median of last 4)
        n = len(df)
        if n >= 4:
            current_anchor = float(df["admissions"].iloc[-4:].median())
        elif n >= 1:
            current_anchor = last_admissions
        else:
            current_anchor = 0.0

        # Step 3: Find prior_current (closest to last_date - 364 days within 28 days)
        prior_current_date = last_date - pd.Timedelta(days=364)
        prior_current = find_closest_value(df, prior_current_date, max_days=28)

        # Step 4: Apply bounded adjustment
        if analogue is not None and prior_current is not None and prior_current > 0:
            scale = min(1.5, max(0.7, current_anchor / prior_current))
            adjusted = analogue * scale
            forecast = 0.75 * adjusted + 0.25 * current_anchor
        elif analogue is not None:
            # prior_current missing or zero, use raw analogue
            forecast = analogue
        else:
            # analogue missing, use current_anchor
            forecast = current_anchor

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
