# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n085. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n041-d001", "hypothesis": "During the influenza growth phase, the week-over-week change in the year-over-year ratio (current season level / last year level at same point) indicates whether the current season is accelerating or decelerating relative to last year. Incorporating this momentum into the multiplicative seasonal forecast should improve accuracy when the ratio is trending, which is typical in autumn onset.", "implementation_instructions": "1. Read task.json for target_end_date; read history.csv sorted by date. 2. Compute last_observed_date, last_observed_value; second_last_date, second_last_value. 3. Compute target_last_year = target_end_date - 364 days; find seasonal_target (±7-day match). 4. Compute recent_last_year = last_observed_date - 364 days; find seasonal_recent (±7-day match). 5. Compute prev_last_year = second_last_date - 364 days; find seasonal_prev (±7-day match). 6. If target_lag_days <= 42 AND seasonal_recent > 0 AND seasonal_prev > 0 AND seasonal_target is not None: current_ratio = last_obs / seasonal_recent; prev_ratio = second_last_value / seasonal_prev; if prev_ratio > 0: momentum = (current_ratio / prev_ratio) ** 0.5; forecast = seasonal_target * current_ratio * momentum; else: forecast = last_obs * (seasonal_target / seasonal_recent). 7. Elif target_lag_days <= 42 AND seasonal_recent > 0 AND seasonal_target is not None: forecast = last_obs * (seasonal_target / seasonal_recent) (parent behavior). 8. Elif seasonal_target is not None: forecast = seasonal_target. 9. Else: forecast = last_observed_value. 10. Fallback: if history has fewer than 2 rows, use last_obs or 0. Clamp to max(0, forecast), ensure finite.", "rationale": "The parent uses a single-point ratio (last_obs/seasonal_recent) assuming the proportionality constant is stable. But the recent data (2, 79, 46, 63, 95, 182) shows the current season is rapidly pulling ahead of last year's pace (ratio went from near-zero to 0.426 in a few weeks), meaning the simple ratio underestimates the target when momentum is positive.", "title": "YoY Ratio Momentum Adjustment for Short-Lag Origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-11"], "expected": "Since current_ratio=182/427≈0.426 and the previous week's ratio (95/seasonal_prev) is expected to be lower (season was still building), momentum>1, so the forecast exceeds the parent's 227.6. The branch taken is the momentum-adjusted formula with forecast = 534 * 0.426 * momentum where momentum>1."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 339.1847403474301. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multiplicative Seasonal Offset forecast for weekly Texas influenza hospital admissions.

Mechanism:
  1. Read task.json to get target_end_date. Read history.csv, sort by date.
  2. Compute target_last_year = target_end_date - 364 days (exactly 52 weeks, same day-of-week).
     Find its admissions (exact match or closest within ±7 days). Call this seasonal_target.
  3. Compute recent_last_year = last_observed_date - 364 days.
     Find its admissions (exact match or closest within ±7 days). Call this seasonal_recent.
  4. Compute target_lag_days = (target_end_date - last_observed_date).days.
  5. If target_lag_days <= 42 AND seasonal_recent is not None AND seasonal_target is not None
     AND seasonal_recent > 0:
       forecast = last_observed_value * (seasonal_target / seasonal_recent)
  6. Elif target_lag_days <= 42 AND seasonal_target is not None AND seasonal_recent is not None:
       forecast = last_observed_value + (seasonal_target - seasonal_recent)  [additive fallback]
  7. Elif seasonal_target is not None: forecast = seasonal_target (seasonal naive fallback).
  8. Else: forecast = last_observed_value.
  9. If history empty, forecast = 0.
  10. Clamp to max(0, forecast), ensure finite.

Rationale:
  The parent (additive seasonal offset, MAE 399.43) uses last_obs + (seasonal_target - seasonal_recent)
  for short-lag origins. This direction replaces the additive offset with a multiplicative ratio
  (last_obs * seasonal_target / seasonal_recent) when seasonal_recent > 0. During the growth phase
  of influenza season (autumn), admissions follow approximately proportional week-over-week changes
  rather than constant absolute changes. The multiplicative approach better captures exponential
  growth dynamics when the base level is low and accelerating. The two mechanisms diverge most when
  seasonal_recent is small relative to seasonal_target, which is typical in early autumn.

  Fallback to additive is used when seasonal_recent == 0 (division by zero), preserving the
  parent's behavior in that edge case.

Control input trace:
  target_end_date = 2024-11-23
  last_observed_date = 2024-11-09
  last_observed_value = 182
  target_lag_days = (2024-11-23 - 2024-11-09).days = 14
  target_last_year = 2024-11-23 - 364 days = 2023-11-25 → seasonal_target = 534
  recent_last_year = 2024-11-09 - 364 days = 2023-11-11 → seasonal_recent = 427
  Since 14 <= 42, seasonal_recent = 427 > 0, seasonal_target = 534:
  forecast = 182 * (534 / 427) ≈ 227.6
"""

import json
import math
import os

import pandas as pd


def find_closest_value(df, target_date, max_days=7):
    """Find the admissions value for target_date (exact match or closest within ±max_days).

    Returns None if no row is within the tolerance.
    """
    mask_exact = df["date"] == target_date
    if mask_exact.any():
        return float(df.loc[mask_exact, "admissions"].iloc[0])

    diff = (df["date"] - target_date).abs()
    mask_close = diff <= pd.Timedelta(days=max_days)
    if mask_close.any():
        idx_close = diff[mask_close].idxmin()
        return float(df.loc[idx_close, "admissions"])

    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_observed_date = df.iloc[-1]["date"]
        last_observed_value = float(df.iloc[-1]["admissions"])

        target_last_year = target_end_date - pd.Timedelta(days=364)
        seasonal_target = find_closest_value(df, target_last_year)

        recent_last_year = last_observed_date - pd.Timedelta(days=364)
        seasonal_recent = find_closest_value(df, recent_last_year)

        target_lag_days = (target_end_date - last_observed_date).days

        if (
            target_lag_days <= 42
            and seasonal_recent is not None
            and seasonal_target is not None
            and seasonal_recent > 0
        ):
            # Multiplicative seasonal ratio
            prediction = last_observed_value * (seasonal_target / seasonal_recent)
        elif (
            target_lag_days <= 42
            and seasonal_target is not None
            and seasonal_recent is not None
        ):
            # Additive fallback (seasonal_recent == 0, cannot divide)
            prediction = last_observed_value + (seasonal_target - seasonal_recent)
        elif seasonal_target is not None:
            # Seasonal naive fallback
            prediction = seasonal_target
        else:
            # Last resort
            prediction = last_observed_value

    if not math.isfinite(prediction):
        prediction = 0.0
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
