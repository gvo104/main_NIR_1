# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n019. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n008-d001", "hypothesis": "For long-lag origins (h>4), replacing the single closest observation with a distance-weighted average of all observations within 21 days of the annual analogue date reduces variance from weekly noise. Expected benefit: more stable long-lag forecasts, particularly when adjacent weeks have similar seasonal values but individual weeks are noisy.", "implementation_instructions": "1. Read ./input/task.json and ./input/history.csv. Sort history by date. 2. Compute h = max(1, round((target_end_date - last_obs_date).days / 7)). 3. If h <= 4 (short-lag): use persistence (forecast = last_obs). 4. If h > 4 (long-lag): a) Compute analogue_date = target_end_date - 364 days. b) Find all observations with |date - analogue_date| <= 21 days. c) If at least one found: compute weighted average where weight_i = 1 / (1 + |date_i - analogue_date|.days). forecast = sum(w_i * val_i) / sum(w_i). d) Fallback: if no observations within 21 days, use median of all admissions. If history is empty, forecast = 0. 5. Clip forecast to max(0, forecast). Write to ./working/prediction.json.", "rationale": "The parent uses a single observation closest to target_end_date - 364 days for long-lag. In the fixed long_lag case, the analogue date is 2023-11-18 (value 123). Adjacent weeks in the same seasonal phase (e.g., 2023-11-11, 2023-11-25) likely have comparable values, and a weighted average would be more robust to a single anomalous week than the single-point estimate.", "title": "Weighted multi-point annual analogue for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Long-lag branch taken (h=29). Forecast is a weighted average of all history observations within 21 days of 2023-11-18 (value 123), yielding a result near 123 that may differ slightly from the single-point value due to inclusion of neighboring weeks."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 349.74285714285713. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-adaptive hybrid: persistence for short-lag, annual analogue for long-lag.

Mechanism:
- Compute h = round((target_end_date - last_obs_date).days / 7), clamped to >= 1.
- If h <= 4: use the last observed admissions value (persistence).
- If h > 4: find the observation whose date is closest to (target_end_date - 364 days)
  and use its admissions value (annual analogue).
- Fallback: if no observation is within 28 days of the annual analogue date, use the
  median of all admissions. If history is empty, forecast = 0.
- Clip forecast to non-negative.

Rationale: SARIMA(s=52) is poorly identified on 83-138 rows. For short-lag origins,
the last observation is a strong predictor. For long-lag origins, the annual analogue
captures the seasonal position. This simple switch should dramatically reduce MAE
versus the parent.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json") as f:
        task = json.load(f)

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Fallback for empty history
    if len(history) == 0:
        forecast = 0.0
    else:
        last_obs_date = history["date"].iloc[-1]
        admissions = history["admissions"].values.astype(float)

        # Compute horizon in weeks
        h = round((target_end_date - last_obs_date).days / 7)
        h = max(h, 1)

        if h <= 4:
            # Persistence: use last observed value
            forecast = float(admissions[-1])
        else:
            # Annual analogue: find observation closest to target_end_date - 364 days
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (history["date"] - target_analogue_date).abs()
            idx = date_diffs.idxmin()
            min_diff_days = date_diffs.iloc[idx].days

            if min_diff_days > 28:
                # Fallback to median if no close observation
                forecast = float(np.median(admissions))
            else:
                forecast = float(admissions[idx])

    forecast = max(0.0, float(forecast))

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
