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

sample_id: n016. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n007-d000", "hypothesis": "When the last released observation is more than 84 days before target_end_date, the parent's current-season ratio is computed from a stale, off-season value and can overstate the next season. Using the prior-year analogue at target_end_date - 364 days for these long-lag origins should reduce large errors on the 161-203 day validation origins while leaving 14-day origins on the parent ratio path.", "implementation_instructions": "Read task.json and history.csv, sort by date. Compute last_obs_date, last_value, and days_to_target = (target_end_date - last_obs_date).days. Define nearest(date, 7) to return the admissions value of the closest history date within 7 days, or None if none. Compute target_prior = nearest(target_end_date - 364 days). If days_to_target > 84: if target_prior is not None, prediction = target_prior; otherwise prediction = last_value. Otherwise use the parent ratio: base_prior = nearest(last_obs_date - 364 days); if base_prior is None or base_prior == 0 or target_prior is None, prediction = last_value; else ratio = clip(last_value/base_prior, 0.1, 10) and prediction = ratio * target_prior. Clamp prediction to nonnegative finite; if nonfinite set 0. Write {'prediction': prediction} to ./working/prediction.json.", "rationale": "The long_lag fixed input has target_lag_days 203, last observation 2024-04-27=163, prior-year last counterpart 2023-04-29=37, and prior-year target 2023-11-18=123. The parent would compute 163/37*123 approx 542, whereas the released November analogue is 123, indicating the stale ratio is unreliable.", "title": "Stale-lag seasonal analogue fallback", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "2024-11-16 minus 2024-04-27 is 203 days, so take the stale branch and use 2023-11-18=123, not 163/37*123 approx 542."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 374.51552933332425. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Ratio-adjusted seasonal forecast for weekly NY influenza hospital admissions.

Mechanism: The prior-year value at the target week is scaled by a ratio
that captures the inter-year intensity shift. The ratio is computed as
the most recent observation divided by its prior-year counterpart
(last_obs_date - 364 days). This adapts the seasonal naive forecast to
the current season's relative strength.

Applicability: Requires both current-season and prior-year data at the
relevant calendar points. History spans at least 2 flu seasons, so
prior-year data should be present.

Fallback: If base_prior is missing or zero, or target_prior is missing,
falls back to persistence (last observed value).

Deviation: None. Implements the direction exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    last_obs_date = history["date"].iloc[-1]
    last_observed_value = float(history["admissions"].iloc[-1])

    # Step 3: Compute prior_year_last_obs and find base_prior
    prior_year_last_obs = last_obs_date - pd.Timedelta(days=364)

    diff_base = (history["date"] - prior_year_last_obs).abs()
    mask_base = diff_base <= pd.Timedelta(days=7)

    base_prior = None
    if mask_base.any():
        closest_idx_base = diff_base[mask_base].idxmin()
        base_prior = float(history.loc[closest_idx_base, "admissions"])

    # Step 4: If base_prior not found or zero, fall back to persistence
    if base_prior is None or base_prior == 0:
        prediction = last_observed_value
        prediction = max(0.0, prediction)
        if not np.isfinite(prediction):
            prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Step 5: Compute ratio
    ratio = last_observed_value / base_prior

    # Step 6: Compute analogue_date and find target_prior
    analogue_date = target_end_date - pd.Timedelta(days=364)

    diff_target = (history["date"] - analogue_date).abs()
    mask_target = diff_target <= pd.Timedelta(days=7)

    target_prior = None
    if mask_target.any():
        closest_idx_target = diff_target[mask_target].idxmin()
        target_prior = float(history.loc[closest_idx_target, "admissions"])

    # Step 7: If target_prior not found, fall back to persistence
    if target_prior is None:
        prediction = last_observed_value
        prediction = max(0.0, prediction)
        if not np.isfinite(prediction):
            prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Step 9: Clamp ratio to [0.1, 10]
    ratio = float(np.clip(ratio, 0.1, 10.0))

    # Step 8: Compute prediction
    prediction = ratio * target_prior

    # Step 10: Clamp prediction to nonnegative, ensure finite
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
