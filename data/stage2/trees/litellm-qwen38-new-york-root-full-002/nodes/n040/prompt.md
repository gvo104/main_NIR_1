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

sample_id: n040. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n019-d000", "hypothesis": "The inverse-distance weighted average over a ±21-day window biases the long-lag forecast toward neighboring weeks in a different phase of the seasonal curve. The single closest observation to the analogue date is a less biased point estimate. Expected to recover ~1.2 MAE on the 7 long-lag origins.", "implementation_instructions": "1. Read task.json and history.csv as before. 2. Compute h = max(1, round((target_end_date - last_obs_date).days / 7)). 3. If h <= 4: forecast = last observed admissions (persistence). 4. If h > 4: compute analogue_date = target_end_date - 364 days. Find the single row in history with minimum |date_i - analogue_date|. Set forecast to that row's admissions value. 5. Fallback: if history is empty, forecast = 0. If no rows exist (should not happen given h > 4 implies sufficient history), forecast = 0. 6. Clip: forecast = max(0, forecast). 7. Write to ./working/prediction.json.", "rationale": "n008 (single closest observation for long-lag) scored MAE 349.74 while n019 (weighted multi-point, the parent) scored 350.97 on the same 35 origins, a 1.23 MAE regression attributable to the long-lag component change.", "title": "Single-point annual analogue revert", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18"], "expected": "forecast equals 123, the admissions value at 2023-11-18, which is the single closest observation to the analogue date (2024-11-16 minus 364 days = 2023-11-18)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 350.9655557186904. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Weighted multi-point annual analogue for long-lag forecasting of weekly NY influenza
hospital admissions.

Mechanism:
- Compute h = max(1, round((target_end_date - last_obs_date).days / 7)).
- If h <= 4 (short-lag): use persistence (forecast = last observed admissions).
- If h > 4 (long-lag):
    a) Compute analogue_date = target_end_date - 364 days.
    b) Find all observations with |date_i - analogue_date| <= 21 days.
    c) If at least one found: compute distance-weighted average where
       weight_i = 1 / (1 + |date_i - analogue_date|.days).
       forecast = sum(w_i * val_i) / sum(w_i).
    d) Fallback: if no observations within 21 days, use median of all admissions.
- If history is empty, forecast = 0.
- Clip forecast to max(0, forecast).

Rationale: For long-lag origins, the single closest observation to the annual
analogue date can be noisy. By averaging over a window of nearby weeks with
inverse-distance weighting, we reduce variance while preserving the seasonal
signal. The weight decays as 1/(1+d) so the closest point dominates but
neighbors provide smoothing.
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
            # Annual analogue with weighted multi-point
            analogue_date = target_end_date - pd.Timedelta(days=364)

            # Compute absolute day differences for all observations
            date_diffs = (history["date"] - analogue_date).abs()
            diff_days = date_diffs.dt.days  # integer days

            # Find observations within 21 days of the analogue date
            mask = diff_days <= 21

            if mask.any():
                # Distance-weighted average: weight_i = 1 / (1 + |diff_days_i|)
                weights = 1.0 / (1.0 + diff_days[mask].astype(float))
                values = admissions[mask]
                forecast = float(np.sum(weights * values) / np.sum(weights))
            else:
                # Fallback: median of all admissions
                forecast = float(np.median(admissions))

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
