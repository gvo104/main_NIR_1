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

sample_id: n039. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n018-d001", "hypothesis": "The parent's hard cap min(prediction, max(last_obs_value, analogue)) systematically suppresses valid high predictions when the season is accelerating and this year is stronger than last year. On origins where the ratio exceeds 1 and the true target value exceeds both last_obs and the single-point analogue, the cap causes under-prediction. Replacing the hard cap with a looser bound of 3x the analogue should reduce MAE on these origins while preventing pathological blowups.", "implementation_instructions": "Modify only the short-lag branch of the parent. Steps: (1) Compute ratio and analogue exactly as the parent does (base_last_year = obs nearest to last_obs_date - 365; analogue = obs nearest to target_end_date - 365; if base_last_year >= 10 then ratio = last_obs / base_last_year, else persistence fallback). (2) prediction = analogue * ratio (or last_obs if persistence fallback). (3) Replace the cap: instead of min(prediction, max(last_obs_value, analogue)), use min(prediction, 3.0 * max(analogue, 1.0)). This allows the prediction to be up to 3x the analogue, accommodating strong interannual differences while preventing extreme values from small denominators. (4) Floor at 0. (5) For long-lag: unchanged from parent. Fallback: if base_last_year < 10, use persistence (last_obs_value) with the same 3x cap applied (min(last_obs_value, 3.0 * max(analogue, 1.0))). If no history, output 0.", "rationale": "The cap min(pred, max(last_obs, analogue)) means the prediction can never exceed the larger of the last observation or the single-point analogue. When the ratio is 2.0 and the analogue is 60, the prediction is capped at max(last_obs, 60) even if the true value is 100+. Across 28 short-lag origins, even a few cases where the cap binds by 20-50 units would meaningfully reduce the overall MAE.", "title": "Cap removal with safety bound for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-02", "2024-11-09", "2024-10-26"], "expected": "On this case the parent's prediction (~64) is below both the old cap (max(34,102)=102) and the new cap (3*102=306), so the expected result is unchanged: prediction ≈ 64. Verify the branch: the cap does not bind, i.e., analogue * ratio < 3.0 * analogue, confirming the new cap is not active here."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 252.13980609349937. Lower is better.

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
  (e) Cap: prediction = min(prediction, max(last_obs_value, analogue)) to prevent runaway
  (f) Floor: prediction = max(prediction, 0.0)
- If lag_days > 30 (long-lag):
  Use windowed annual analogue: average of observations within +/-14 days of (target_end_date - 365).
  Fallback to nearest single observation if window is empty; fallback to 0 if no history.

Rationale: When flu is in-season and rising, pure persistence underestimates the target
because the season is still developing. Scaling the annual analogue by the year-over-year
ratio (current_level / last_year_same_time) captures both the seasonal position and the
interannual intensity change, yielding a prediction between persistence and the raw analogue.

Deviations from plan: None. The implementation follows the direction exactly.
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

            # (e) Cap: prevent runaway above both current level and analogue
            prediction = min(prediction, max(last_obs_value, analogue))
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
