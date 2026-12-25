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

sample_id: n031. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n014-d001", "hypothesis": "For the seven long-lag origins (161-203 day gaps), the parent uses only last year's target week and discards current level. When the recent level is above the same prior-year period, the target-week amplitude is likely amplified; a bounded multiplicative adjustment of the annual analogue, blended with the recent median, should reduce systematic under-forecast on elevated seasons and remains close to the parent when current/prior level ratio is near 1.", "implementation_instructions": "Read ./input/history.csv and ./input/task.json; sort by date and use only supplied rows. Let target=target_end_date, last_date/last be the final row, gap_days=(target-last_date).days. If gap_days>28: analogue_date=target-364d; analogue=closest row within 14 days, otherwise median of last 4, otherwise last. current_anchor=median of last 4 rows, otherwise last, otherwise 0. prior_current_date=last_date-364d; prior_current=closest row within 28 days. If analogue is finite and prior_current exists and prior_current>0: scale=min(1.5,max(0.7,current_anchor/prior_current)); adjusted=analogue*scale; forecast=0.75*adjusted+0.25*current_anchor. If prior_current is missing or zero: forecast=analogue. If analogue is missing: forecast=current_anchor. If gap_days<=28, retain the parent short-lag seasonal-ratio/trend logic. Clip nonnegative and replace nonfinite values with last before writing prediction.", "rationale": "The seven long-lag origins are 161-203 days from the last observation; long_lag shows last 2024-04-27=151 and last-4 median 152.5, while 2023-04-29=26 and 2023-11-18=360, so the parent's 360 annual analogue discards a large current/prior level difference.", "title": "Bounded current-amplitude adjusted annual analogue for long lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Long-lag adjusted branch active: analogue 360 from 2023-11-18, prior_current 26 from 2023-04-29, last-4 median ending 2024-04-27 is 152.5; scale clamps to 1.5, prediction about 0.75*540+0.25*152.5=443.1, finite nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 454.5450995653339. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Seasonal ratio scaling for short-lag forecasting of weekly California
influenza hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days):
  a) Compute last_year_target = target_end_date - 364 days
     and last_year_current = last_date - 364 days.
  b) Find the history row closest to last_year_target (within 21 days) → ly_target_val.
  c) Find the history row closest to last_year_current (within 21 days) → ly_current_val.
  d) If both found and ly_current_val > 0: ratio = ly_target_val / ly_current_val;
     seasonal_fc = last_admissions * ratio.
  e) trend_fc = last_admissions + 0.3*(last_admissions - prev_admissions)
     (fallback to last_admissions if <2 rows).
  f) forecast = 0.6 * seasonal_fc + 0.4 * trend_fc.
  g) If either last-year row not found within 21 days or ly_current_val == 0:
     forecast = trend_fc.
- Long-lag (gap > 28 days): Use the annual analogue (target_end_date - 364 days)
  as the forecast, finding the closest history row within 14 days.
  Fallbacks: median of last 4 observations, then single last observation.

Applicability: Works across all 35 rolling origins where the last observation
can be up to 203 days before the target date. The seasonal ratio captures the
multiplicative shape of the flu season's week-to-week progression, scaling the
current level by the ratio of last year's target-week to last year's current-week.
This captures seasonal acceleration that the fixed-beta trend misses.

Control check: With last=142 (2024-11-09), prev=89 (2024-11-02),
gap=14 days, ly_target=459 (2023-11-25), ly_current=231 (2023-11-11):
  ratio = 459/231 ≈ 1.987
  seasonal_fc = 142 * 1.987 ≈ 282.1
  trend_fc = 142 + 0.3*(142-89) = 157.9
  forecast = 0.6*282.1 + 0.4*157.9 ≈ 232.4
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
        # Short-lag: seasonal ratio + trend blend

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
