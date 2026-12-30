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

sample_id: n048. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n023-d000", "hypothesis": "For 14-day lag origins, the forecast horizon is two weeks beyond the last released week. The previous year's two-week growth from the week matching the last observation to the week matching the target is a strong seasonal signal when recent admissions are low and ramping. Blending it with parent one-step momentum should reduce short-lag MAE while preserving the parent long-lag behavior.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. If n_rows==0 predict 0. Compute last_obs_date and lag_days=(target_end_date-last_obs_date).days. If lag_days<=28: parent_short=last+0.3*(last-prev) if n_rows>=2 else last. Use 364-day week-year alignment: d_last=last_obs_date-364d, d_target=target_end_date-364d. Select the closest observation to d_last within 10 days and the closest observation to d_target within 10 days by calendar date, never by row offset. If either is missing or the d_last value is <=0, fallback to parent_short. Otherwise growth=clip(prior_target_value/prior_last_value,0.5,2.0), scaled=last_value*growth, prediction=0.5*parent_short+0.5*scaled. If lag_days>28, use the supplied parent long-lag logic unchanged. Finally enforce finite nonnegative and write ./working/prediction.json.", "rationale": "In the supplied short_lag case, 2024-11-09=34 after 2024-11-02=27 gives parent momentum 36.1 for target 2024-11-23. The supplied prior-year rows 2023-11-11=54 and 2023-11-25=102 show about 1.89x growth over the same interval, so one-step persistence may understate the target.", "title": "Seasonally scaled short-lag momentum", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Short-lag branch with lag=14; prior_last=54 on 2023-11-11 and prior_target=102 on 2023-11-25 give growth 1.889, so prediction is greater than 36.1 and less than 102."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 244.81428571428572. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Near-exact long-lag seasonal anchor with momentum-adjusted persistence for short-lag origins.

Mechanism:
  - Compute lag_days = (target_end_date - last_observation_date).days.
  - If lag_days <= 28 (short-lag):
      Momentum-adjusted persistence: last_value + 0.3 * (last_value - previous_value)
      if n_rows >= 2, else last_value.
  - If lag_days > 28 (long-lag):
      If n_rows < 53: month-median fallback (target month ± 1 month, else overall median).
      Otherwise: compute absolute date differences to target_end_date - 365 days.
        - If the closest observation is within 7 days, predict that single observation
          (near-exact seasonal anchor).
        - Otherwise, predict the median of the up-to-three nearest observations.
  - If history is empty: predict 0.

Key improvement over parent:
  The parent used a ±14-day window and the mean of 3 nearest as fallback.
  This version tightens the anchor to ±7 days (preserving exact matches more reliably)
  and uses median instead of mean for the 3-nearest fallback (more robust to outliers).

Applicability:
  - Short-lag origins (lag <= 28 days): momentum tracks the current seasonal ramp.
  - Long-lag origins (lag > 28 days): the near-exact anchor exploits the fact that
    a previous-year observation only a few days from the target is a near-exact
    seasonal analogue, reducing MAE on the seven long-lag validation origins.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: momentum-adjusted persistence
            if n_rows >= 2:
                last_value = float(df["admissions"].iloc[-1])
                prev_value = float(df["admissions"].iloc[-2])
                prediction = last_value + 0.3 * (last_value - prev_value)
            else:
                prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: seasonal anchor
            if n_rows < 53:
                # Fallback: median of observations in target month ± 1 month
                target_month = target_end_date.month
                months_in_range = {
                    ((target_month - 1) % 12) + 1,
                    target_month,
                    ((target_month + 1) % 12) + 1,
                }
                mask = df["date"].dt.month.isin(months_in_range)
                if mask.sum() > 0:
                    prediction = float(df.loc[mask, "admissions"].median())
                else:
                    prediction = float(df["admissions"].median())
            else:
                # Main mechanism: near-exact seasonal anchor
                target_minus_1yr = target_end_date - pd.Timedelta(days=365)

                # Compute absolute date differences to the 1-year-prior target
                date_diffs = (df["date"] - target_minus_1yr).abs()
                closest_idx = date_diffs.idxmin()
                closest_diff = date_diffs[closest_idx]

                if closest_diff <= pd.Timedelta(days=7):
                    # Near-exact anchor: within 7 days, use that single observation
                    prediction = float(df.loc[closest_idx, "admissions"])
                else:
                    # No observation within 7 days: median of up-to-three nearest
                    n_nearest = min(3, n_rows)
                    nearest_indices = date_diffs.nsmallest(n_nearest).index
                    prediction = float(df.loc[nearest_indices, "admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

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
