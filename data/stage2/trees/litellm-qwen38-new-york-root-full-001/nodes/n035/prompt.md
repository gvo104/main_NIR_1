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

sample_id: n035. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n016-d001", "hypothesis": "Averaging prior-year values over a ±2-week window around the target prior-year date reduces sensitivity to a single week's value, giving a more stable seasonal level for the 7 long-lag origins.", "implementation_instructions": "In the stale branch (days_to_target > 84): (1) Compute target_prior_date = target_end_date - 364 days. (2) Collect all history rows whose dates fall within [target_prior_date - 14 days, target_prior_date + 14 days]. (3) If at least one such row exists, prediction = mean of those admissions values. (4) If no rows in the window, fall back to the parent's nearest_value with 7-day window; if still None, use last_value. Clamp to nonnegative.", "rationale": "The parent uses a single nearest prior-year point for stale-lag origins; flu-season values change rapidly week-to-week near peak, so a ±2-week average better represents the seasonal level at that calendar position.", "title": "Window-averaged prior-year analogue for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "Stale branch taken (days_to_target=203); prediction is the mean of all history values with dates in [2023-11-04, 2023-12-02], which includes the calendar value 123 at 2023-11-18 and any other rows in that window."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 334.0398536576485. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Stale-lag seasonal analogue fallback for weekly NY influenza hospital admissions.

Mechanism: When the last released observation is more than 84 days before
target_end_date, the parent's current-season ratio is computed from a stale,
off-season value and can overstate the next season. In this case, we use the
prior-year analogue at target_end_date - 364 days directly. For origins with
days_to_target <= 84, we use the parent's ratio-adjusted seasonal forecast.

Applicability: Requires at least one prior-year observation near the target
week (within 7 days of target_end_date - 364 days) for the stale branch, or
near last_obs_date - 364 days for the ratio branch.

Fallback: If the prior-year analogue is missing, falls back to persistence
(last observed value).

Deviation: None. Implements the direction exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def nearest_value(history, target_date, window_days=7):
    """Return the admissions value of the closest history date within window_days, or None."""
    diff = (history["date"] - target_date).abs()
    mask = diff <= pd.Timedelta(days=window_days)
    if not mask.any():
        return None
    closest_idx = diff[mask].idxmin()
    return float(history.loc[closest_idx, "admissions"])


def write_prediction(prediction):
    """Clamp to nonnegative finite and write prediction.json."""
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    last_obs_date = history["date"].iloc[-1]
    last_value = float(history["admissions"].iloc[-1])

    days_to_target = (target_end_date - last_obs_date).days

    # Compute target_prior: nearest value at target_end_date - 364 days
    target_prior_date = target_end_date - pd.Timedelta(days=364)
    target_prior = nearest_value(history, target_prior_date)

    if days_to_target > 84:
        # Stale branch: use prior-year analogue directly
        if target_prior is not None:
            prediction = target_prior
        else:
            prediction = last_value
    else:
        # Ratio branch (parent logic)
        base_prior_date = last_obs_date - pd.Timedelta(days=364)
        base_prior = nearest_value(history, base_prior_date)

        if base_prior is None or base_prior == 0 or target_prior is None:
            prediction = last_value
        else:
            ratio = last_value / base_prior
            ratio = float(np.clip(ratio, 0.1, 10.0))
            prediction = ratio * target_prior

    write_prediction(prediction)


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
