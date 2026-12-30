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

sample_id: n048. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n023-d000", "hypothesis": "The ratio of the recent level to the same-calendar-week-last-year captures inter-annual season intensity. Scaling the annual analogue by a damped version of this ratio produces a more accurate long-lag forecast than a fixed-weight level blend, because it adapts to whether this year's season is running stronger or weaker than last year's.", "implementation_instructions": "Short-lag (target_lag_days <= 14): pure persistence (last observation), unchanged from parent. Long-lag (target_lag_days > 14): (1) Find the observation closest to target_end_date - 364 days; call it analogue_value. (2) Find the observation closest to last_obs_date - 364 days; call it same_period_last_year. (3) If same_period_last_year exists, is within 21 days of its target date, and is > 0: compute ratio = recent_level / same_period_last_year; damped_ratio = 1.0 + 0.3 * (ratio - 1.0); scaled_analogue = analogue_value * damped_ratio; prediction = 0.6 * recent_level + 0.4 * scaled_analogue. (4) Fallback: if same_period_last_year is missing, zero, or > 21 days from its target date, fall back to the parent's adaptive blend (relative_diff threshold logic). (5) Safety: if prediction is not finite or negative, use median of all observations. Required inputs: history.csv, task.json. No additional packages beyond stdlib, numpy, pandas.", "rationale": "In the long_lag case, the recent level (266 on 2024-04-27) is approximately 1.94x the same period last year (137 on 2023-04-29), indicating a stronger season. The parent's level blend (0.8*266 + 0.2*652 = 343) discards this inter-annual signal entirely and under-weights the analogue.", "title": "Seasonal ratio-scaled analogue for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "prediction > 400: ratio=266/137=1.94, damped=1.28, scaled_analogue=652*1.28=835, pred=0.6*266+0.4*835=494 (vs parent 343)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 405.23428571428576. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Adaptive long-lag blend weight based on recent-analogue agreement for weekly Florida
influenza hospital admissions.

Mechanism:
- Short-lag (target_lag_days <= 14): Pure persistence (last observation), unchanged from parent.
- Long-lag (target_lag_days > 14): Convex blend of the recent level (last observation)
  and the annual analogue (closest observation to target_end_date - 364 days), with
  adaptive analogue weight:
    * If relative_diff < 0.3 (agreement): weight_analogue = 0.5
    * If relative_diff >= 0.3 (disagreement): weight_analogue = 0.2
  where relative_diff = |recent_level - analogue_value| / max(recent_level, analogue_value, 1)

This reduces over-prediction on long-lag origins where the analogue is from a peak-season
week but the recent level is from a trough (or vice versa).

Fallbacks:
- If n_rows < 53 or the closest analogue observation is more than 21 days from the
  target analogue date, fall back to persistence (last observation).
- If prediction is not finite or negative, use the median of all observations.

Deviation from parent: The parent used a fixed 0.6/0.4 blend. This version adapts the
analogue weight downward (from 0.4 to 0.2) when recent and analogue values disagree
substantially, and slightly upward (from 0.4 to 0.5) when they agree, to better
handle different seasonal regimes.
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
        # Long-lag: adaptive seasonal blend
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

                # Compute relative difference
                denom = max(recent_level, analogue_value, 1.0)
                relative_diff = abs(recent_level - analogue_value) / denom

                # Adaptive weight
                if relative_diff < 0.3:
                    weight_analogue = 0.5
                else:
                    weight_analogue = 0.2

                prediction = (
                    1.0 - weight_analogue
                ) * recent_level + weight_analogue * analogue_value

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
