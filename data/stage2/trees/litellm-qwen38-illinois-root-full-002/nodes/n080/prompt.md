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

sample_id: n080. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n039-d000", "hypothesis": "The 3x-analogue cap introduced in n039 allows over-prediction on origins where the ratio-adjusted value exceeds the true target. The tighter cap max(last_obs_value, analogue) from n018 (MAE 252 vs 302) provides a natural upper bound that prevents the ratio from inflating the prediction beyond what is supported by either the current level or last year's level at the same point in the season.", "implementation_instructions": "In the short-lag branch (lag_days <= 30), after computing prediction = analogue * ratio (or the persistence fallback), replace the cap line 'prediction = min(prediction, 3.0 * max(analogue, 1.0))' with 'prediction = min(prediction, max(last_obs_value, analogue))'. Keep the floor max(prediction, 0.0) unchanged. No other changes. Fallback: if both last_obs_value and analogue are 0, the cap is 0 and prediction becomes 0, which is correct (no signal).", "rationale": "n018 with cap min(prediction, max(last_obs_value, analogue)) achieved MAE 252.14; n039 with cap min(prediction, 3.0*max(analogue,1.0)) regressed to MAE 302.21. The 28 short-lag origins dominate the score, and the looser cap systematically permits higher predictions that overshoot on average.", "title": "Revert cap to n018 bound", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "base_last_year=54 (nearest to 2023-11-09), analogue=102 (nearest to 2023-11-23), ratio=34/54, prediction=102*(34/54)≈64.3. Cap=max(34,102)=102 does not bind since 64.3<102. Final prediction≈64.3."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 302.20724521808904. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Ratio-adjusted annual analogue for short-lag, windowed annual analogue for long-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 30 (short-lag):
  (a) Find observation nearest to (last_obs_date - 365 days) -> base_last_year
  (b) Find observation nearest to (target_end_date - 365 days) -> analogue
  (c) If base_last_year >= 10: ratio = last_obs_value / base_last_year; prediction = analogue * ratio
  (d) Else: prediction = last_obs_value (persistence fallback when denominator too small)
  (e) Cap: prediction = min(prediction, 3.0 * max(analogue, 1.0)) to allow strong
      interannual differences while preventing pathological blowups from small denominators.
  (f) Floor: prediction = max(prediction, 0.0)
- If lag_days > 30 (long-lag):
  Use windowed annual analogue: average of observations within +/-14 days of (target_end_date - 365).
  Fallback to nearest single observation if window is empty; fallback to 0 if no history.

Deviations from parent: The hard cap min(prediction, max(last_obs_value, analogue)) is replaced
with a looser bound of 3x the analogue. This allows the prediction to exceed both last_obs and
the single-point analogue when the season is accelerating and this year is stronger than last
year, reducing systematic under-prediction on origins where the ratio exceeds 1 and the true
target exceeds both last_obs and the analogue. The 3x multiplier prevents extreme values from
small denominators.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Load task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Load history
    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    series = df.set_index("date")["admissions"].astype(float)

    if len(series) == 0:
        prediction = 0.0
    else:
        last_obs_date = series.index[-1]
        last_obs_value = float(series.iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 30:
            # Short-lag: ratio-adjusted annual analogue
            # (a) base_last_year: observation nearest to last_obs_date - 365 days
            base_target = last_obs_date - pd.Timedelta(days=365)
            base_idx = series.index.get_indexer([base_target], method="nearest")[0]
            base_last_year = float(series.iloc[base_idx])

            # (b) analogue: observation nearest to target_end_date - 365 days
            analogue_target = target_end_date - pd.Timedelta(days=365)
            analogue_idx = series.index.get_indexer(
                [analogue_target], method="nearest"
            )[0]
            analogue = float(series.iloc[analogue_idx])

            # (c) or (d): compute prediction
            if base_last_year >= 10:
                ratio = last_obs_value / base_last_year
                prediction = analogue * ratio
            else:
                # Denominator too small, fallback to persistence
                prediction = last_obs_value

            # (e) Cap: looser bound of 3x analogue to allow strong interannual differences
            prediction = min(prediction, 3.0 * max(analogue, 1.0))
            # (f) Floor
            prediction = max(prediction, 0.0)
        else:
            # Long-lag: windowed annual analogue
            analogue_target = target_end_date - pd.Timedelta(days=365)
            window_start = analogue_target - pd.Timedelta(days=14)
            window_end = analogue_target + pd.Timedelta(days=14)

            mask = (series.index >= window_start) & (series.index <= window_end)
            windowed = series[mask]

            if len(windowed) > 0:
                prediction = float(windowed.mean())
            else:
                # Fallback to nearest single observation
                idx = series.index.get_indexer([analogue_target], method="nearest")[0]
                if idx >= 0:
                    prediction = float(series.iloc[idx])
                else:
                    prediction = 0.0

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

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
