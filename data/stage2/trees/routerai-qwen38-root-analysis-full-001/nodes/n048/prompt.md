# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n048. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n023-d000", "hypothesis": "When target_lag_days <= 14 and recent weeks are in a seasonal ramp, projecting the last value along the prior-year two-week shape reduces persistence bias; a 50% blend with the last value limits noise. Expected benefit on short-lag origins near fall/winter transitions.", "implementation_instructions": "Read task.json and history.csv. If no rows predict 0; if one row predict it. Let last_date and last_val be the latest row. If (target_end-last_date).days <= 14, compute target_anchor=target_end-364d and recent_anchor=last_date-364d. Pick the closest row to each anchor within 35d; on ties pick the earlier date. If either is missing or recent_val<=0, predict last_val. Else ratio=clip(last_val/recent_val,0.5,2.0), scaled=target_val*ratio, and prediction=0.5*last_val+0.5*scaled. For target_lag>14, keep parent behavior: weighted up-to-3 inverse-distance annual analogue around target_end-364d, fallback median. Finalize as finite nonnegative.", "rationale": "Parent discards the prior-year seasonal progression for short-lag origins. In short_lag, recent_rows rise 261 to 2516, while calendar_rows give 2023-11-11=2776 and 2023-11-25=4387, a 14-day growth factor of 1.58, showing a usable one-year-ahead shape.", "title": "Damped seasonal-ratio short-lag forecast", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Short-lag branch: last row 2024-11-09 is 14d before target 2024-11-23. Nearest target-analogue is 2023-11-25 (4387); nearest recent-analogue is 2023-11-11 (2776). Ratio 2516/2776 is unclipped, so prediction=0.5*2516+0.5*4387*2516/2776=3246.06."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6237.831428571429. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Weighted multi-point annual analogue for long-lag forecasting of weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target_lag_days <= 14): Persistence - use the last observed value.
  Rationale: When the target is close to the last observation, the most recent value
  is the best predictor.

- Long-lag regime (target_lag_days > 14): Weighted multi-point annual analogue.
  Compute anchor = target_end_date - 364 days. Find all rows in history within 21 days
  of anchor. If more than 3 exist, take the 3 closest. Compute inverse-distance weights
  w_i = 1.0 / (1.0 + |date_diff_i|.days), normalize to sum to 1, and predict the
  weighted average of their admissions.

  Rationale: A single annual analogue point is sensitive to one noisy week. Averaging
  the 3 closest observations to the anchor with inverse-distance weights reduces
  variance while preserving the seasonal signal. Expected small MAE reduction on the
  long-lag origins where a single off-week could shift the forecast by hundreds of
  admissions.

Fallbacks:
- 0 rows: predict 0.0
- 1 row: predict that value
- No rows within 21 days of anchor: median of all observations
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
    elif n_rows == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_observed_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_observed_date).days

        if target_lag_days <= 14:
            # Short-lag: persistence
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: weighted multi-point annual analogue
            anchor = target_end_date - pd.Timedelta(days=364)

            # Find all rows within 21 days of anchor
            date_diffs = (df["date"] - anchor).abs()
            mask = date_diffs <= pd.Timedelta(days=21)
            candidates = df[mask].copy()
            candidates["abs_diff_days"] = date_diffs[mask].dt.days

            if len(candidates) == 0:
                # Fallback: median of all observations
                prediction = float(df["admissions"].median())
            else:
                # Take up to 3 closest
                if len(candidates) > 3:
                    candidates = candidates.nsmallest(3, "abs_diff_days")

                # Compute inverse-distance weights
                weights = 1.0 / (1.0 + candidates["abs_diff_days"].values.astype(float))
                weights = weights / weights.sum()

                # Weighted average
                prediction = float(
                    np.dot(weights, candidates["admissions"].values.astype(float))
                )

    # Ensure finite and nonnegative
    prediction = float(prediction)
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
