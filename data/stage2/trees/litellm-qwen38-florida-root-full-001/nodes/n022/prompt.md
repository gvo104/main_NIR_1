# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n022. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n010-d000", "hypothesis": "On short-lag origins during the rising phase of flu season (Oct–Dec), the target week is typically higher than the last observation week. A seasonal ratio (last_obs / last_year_same_period) applied to last_year_target_period captures the expected week-over-week seasonal increase, reducing systematic under-prediction relative to pure persistence.", "implementation_instructions": "For short-lag (target_lag_days <= 14): (1) Find the observation closest to (last_obs_date - 364 days) in history; call it last_year_recent. (2) Find the observation closest to (target_end_date - 364 days); call it last_year_target. (3) If both are within 21 days of their respective anchor dates and last_year_recent > 0: ratio = last_obs_value / last_year_recent; prediction = ratio * last_year_target. (4) Fallbacks: if either anchor is missing or >21 days off, or ratio > 5 or ratio < 0.2, fall back to pure persistence (last_obs_value). For long-lag (target_lag_days > 14): keep parent logic unchanged (0.6*recent + 0.4*analogue with same fallbacks). Safety: if prediction is not finite or negative, use median of all observations.", "rationale": "The parent uses pure persistence on 28 of 35 origins. In the short_lag case, the last observation (2024-11-09, value 347) is in a rising phase: last year the same period (2023-11-11) was 462 and the target period (2023-11-25) was 701, a 52% jump. Pure persistence would forecast 347, ignoring this seasonal acceleration.", "title": "Seasonal-ratio adjusted forecast for short-lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "ratio = 347/462 ≈ 0.751; prediction = 0.751 × 701 ≈ 526, which is greater than the pure-persistence value of 347"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 404.93142857142857. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Damped seasonal blend for long-lag origins in weekly Florida influenza hospital admissions.

Mechanism:
- Short-lag (target_lag_days <= 14): Pure persistence (last observation), unchanged from parent.
- Long-lag (target_lag_days > 14): Convex blend of the recent level (last observation)
  and the annual analogue (closest observation to target_end_date - 364 days),
  with weights 0.6 (recent) and 0.4 (analogue). This damps the extreme seasonal jump
  that the parent's pure analogue approach produces on long-lag origins.

Fallbacks:
- If n_rows < 53 or the closest analogue observation is more than 21 days from the
  target analogue date, fall back to persistence (last observation).
- If prediction is not finite or negative, use the median of all observations.

Deviation from parent: The parent used the raw annual analogue for long-lag origins.
This version blends it with the recent level to reduce over-prediction when the
analogue is in a different seasonal regime than the recent data suggests.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json for target_end_date
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)
    last_obs_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])

    # Compute target_lag_days: gap between last observation and target
    target_lag_days = (target_end_date - last_obs_date).days

    if target_lag_days <= 14:
        # Short-lag: use most recent observation (persistence)
        prediction = last_obs_value
    else:
        # Long-lag: damped seasonal blend
        if n_rows < 53:
            # Fallback: insufficient history for reliable analogue
            prediction = last_obs_value
        else:
            analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - analogue_date).abs()
            min_diff_idx = int(date_diffs.idxmin())
            min_diff_days = int(date_diffs.iloc[min_diff_idx].days)

            if min_diff_days > 21:
                # Fallback: no close analogue match
                prediction = last_obs_value
            else:
                analogue_value = float(df.loc[min_diff_idx, "admissions"])
                recent_level = last_obs_value
                prediction = 0.6 * recent_level + 0.4 * analogue_value

    # Safety: ensure prediction is finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())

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
