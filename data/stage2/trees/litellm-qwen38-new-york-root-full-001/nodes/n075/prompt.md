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

sample_id: n075. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n036-d001", "hypothesis": "The ratio of total season admissions between consecutive years is a more robust intensity indicator than a single peak, integrating over the full season and reducing sensitivity to peak timing differences. For the 7 long-lag origins, scaling the prior-year target value by the season-total ratio should reduce error compared to the parent's plain seasonal naive. Expected effect: lower MAE on the 7 stale origins, no change on the 28 fresh origins.", "implementation_instructions": "1. Read history.csv and task.json. Compute days_to_target = (target_end_date - last_obs_date).days. 2. If days_to_target <= 84: use the parent's fresh branch (most-recent ratio) unchanged. 3. If days_to_target > 84: (a) Delineate current season: all rows with date >= Sep 1 of the year containing last_obs_date (or history start if later) through last_obs_date. (b) Delineate prior season: all rows with date >= Sep 1 of the prior year through the last date before the current season's first date. (c) total_current = sum of admissions in current season; total_prior = sum of admissions in prior season. (d) If both seasons have >= 4 obs and total_prior > 0: total_ratio = clip(total_current / total_prior, 0.2, 5.0). (e) target_prior = nearest value within 7 days of target_end_date - 364d. (f) prediction = total_ratio * target_prior if target_prior is not None, else last_observed_value. 4. Fallback: if either season has < 4 obs or total_prior <= 0 or target_prior is None, use parent's stale branch (target_prior if found, else last_observed_value). 5. Clamp to [0, inf), ensure finite. Write to ./working/prediction.json.", "rationale": "The long_lag history (83 rows, 2022-10-01 to 2024-04-27) contains two full flu seasons. The 2023-24 season reached values of 357-411, while the 2022-23 season was much milder. The season-total ratio captures this overall intensity shift more stably than a single-week or peak ratio, and the parent's stale branch discards it entirely by using only the prior-year value.", "title": "Season-total intensity ratio for stale origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-06", "2024-04-27", "2023-11-18"], "expected": "prediction > 123 because the 2023-24 season total (including values 357-411) far exceeds the 2022-23 season total, yielding total_ratio > 1 applied to target_prior = 123"}}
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
Most-recent-ratio seasonal forecast for weekly NY influenza hospital admissions.

Mechanism: Uses only the most recent valid current/prior-year ratio to project
the prior-year value at the target date. Specifically:
1. Take the last history row (most recent observation).
2. Find its prior-year counterpart (nearest date within 7 days of last_obs_date - 364d).
3. If found and prior_val > 0, compute ratio = last_val / prior_val, clipped to [0.1, 10].
4. Find target_prior = value at nearest date within 7 days of target_end_date - 364d.
5. prediction = ratio * target_prior.

Stale-data fallback: If the last observation is more than 84 days before the target,
use the prior-year value at the target date (or last observed value if unavailable).

Fallback: If no valid ratio (prior_val is None or 0), use persistence (last observed value).

Deviation: None. Implements the direction exactly as specified. The key change from the
parent (n017) is replacing the median-of-4-ratios with the single most recent ratio,
which avoids diluting the current seasonal signal with stale ratios from earlier in the season.
"""

import json
import os
import numpy as np
import pandas as pd


def nearest_date_value(history_dates, history_values, target_date, tolerance_days=7):
    """Find the value in history closest to target_date within tolerance_days.
    Returns None if no match found."""
    diffs = (history_dates - target_date).abs()
    mask = diffs <= pd.Timedelta(days=tolerance_days)
    if mask.any():
        idx = diffs[mask].idxmin()
        return float(history_values.loc[idx])
    return None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    last_obs_date = history["date"].iloc[-1]
    last_observed_value = float(history["admissions"].iloc[-1])

    days_to_target = (target_end_date - last_obs_date).days

    # Stale data fallback: if last observation is more than 84 days before target
    if days_to_target > 84:
        target_prior_date = target_end_date - pd.Timedelta(days=364)
        target_prior = nearest_date_value(
            history["date"], history["admissions"], target_prior_date
        )
        if target_prior is not None:
            prediction = target_prior
        else:
            prediction = last_observed_value
        prediction = max(0.0, prediction)
        if not np.isfinite(prediction):
            prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Fresh branch: use only the most recent valid ratio
    d = last_obs_date
    v = last_observed_value
    prior_date = d - pd.Timedelta(days=364)
    prior_val = nearest_date_value(history["date"], history["admissions"], prior_date)

    if prior_val is None or prior_val <= 0:
        # Fallback to persistence
        prediction = last_observed_value
        prediction = max(0.0, prediction)
        if not np.isfinite(prediction):
            prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    ratio = v / prior_val
    ratio = float(np.clip(ratio, 0.1, 10.0))

    # Find target_prior
    target_prior_date = target_end_date - pd.Timedelta(days=364)
    target_prior = nearest_date_value(
        history["date"], history["admissions"], target_prior_date
    )

    if target_prior is None:
        prediction = last_observed_value
    else:
        prediction = ratio * target_prior

    # Clamp to nonnegative finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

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
