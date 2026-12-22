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

sample_id: n036. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n017-d000", "hypothesis": "The median of 4 ratios dilutes the most recent seasonal signal. Using only the most recent valid current/prior-year ratio (as in n007) should recover the ~49 MAE points lost by smoothing, because the latest ratio best captures the current season's intensity relative to the prior year at the target's seasonal position.", "implementation_instructions": "1. Read task.json to get target_end_date; read history.csv, sort by date. 2. Compute days_to_target = (target_end_date - last_obs_date).days. 3. If days_to_target > 84 (stale): use prior-year value at target (nearest date within 7 days of target_end_date - 364d); if unavailable, use last observed value. 4. Fresh branch: take the last history row. Find its prior-year counterpart (nearest date within 7 days of last_obs_date - 364d). If found and prior_val > 0, compute ratio = last_val / prior_val. Clip ratio to [0.1, 10]. 5. Find target_prior = value at nearest date within 7 days of target_end_date - 364d. 6. prediction = ratio * target_prior. If target_prior is None, fall back to last_observed_value. 7. Clamp to max(0, prediction); if not finite, set to 0. Write to ./working/prediction.json. Fallback: if no valid ratio (prior_val is None or 0), use persistence (last observed value).", "rationale": "n007 (single-week ratio, MAE 374.52) outperforms n017 (median of 4 ratios, MAE 423.72) by 49 points, and both outperform the persistence baseline (n000, MAE 370.46) only marginally. The median over 4 weeks averages in stale ratios from earlier in the season when the intensity relationship was different.", "title": "Most-recent-ratio seasonal forecast", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Most recent ratio = 55/88 = 0.625; target prior = 178; prediction = 0.625*178 = 111.25"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 423.7200894906476. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Fresh-lag multi-week intensity ratio forecast for weekly NY influenza hospital admissions.

Mechanism: Instead of using a single-week ratio (last observation / its prior-year counterpart),
this method smooths the intensity ratio over the last up to 4 valid current/prior-year week pairs.
For each of the last 4 history rows, we find the prior-year counterpart (nearest date within 7 days
of d - 364 days) and compute the ratio v/prior. The smoothed ratio is the median of all valid ratios
(if at least 2 are available) or the most recent valid ratio (if only 1). This reduces single-week
noise while maintaining the seasonal target-analogue mechanism.

Stale-data fallback: If the last observation is more than 84 days before the target, we use a
simple seasonal fallback (prior-year value at target date, or last value if unavailable).

Applicability: Requires at least 2 years of history for prior-year matching. The 7-day tolerance
handles minor date misalignments.

Deviation: None. Implements the direction exactly as specified.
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

    # Fresh branch: collect last up to 4 history rows
    n_recent = min(4, len(history))
    recent = history.iloc[-n_recent:]

    # For each recent row, find prior-year counterpart and compute ratio
    valid_ratios = []  # list of (date, ratio) for chronological ordering
    for i in range(len(recent)):
        d = recent["date"].iloc[i]
        v = float(recent["admissions"].iloc[i])
        prior_date = d - pd.Timedelta(days=364)
        prior_val = nearest_date_value(
            history["date"], history["admissions"], prior_date
        )
        if prior_val is not None and prior_val > 0:
            ratio_i = v / prior_val
            valid_ratios.append((d, ratio_i))

    # If no valid ratios, fall back to persistence
    if not valid_ratios:
        prediction = last_observed_value
        prediction = max(0.0, prediction)
        if not np.isfinite(prediction):
            prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Compute smoothed ratio
    if len(valid_ratios) >= 2:
        smoothed_ratio = float(np.median([r for _, r in valid_ratios]))
    else:
        # Use the last chronological valid ratio
        smoothed_ratio = valid_ratios[-1][1]

    # Clip ratio to [0.1, 10]
    smoothed_ratio = float(np.clip(smoothed_ratio, 0.1, 10.0))

    # Find target_prior
    target_prior_date = target_end_date - pd.Timedelta(days=364)
    target_prior = nearest_date_value(
        history["date"], history["admissions"], target_prior_date
    )

    if target_prior is None:
        prediction = last_observed_value
    else:
        prediction = smoothed_ratio * target_prior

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
