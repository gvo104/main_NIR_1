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

sample_id: n071. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n034-d001", "hypothesis": "The ratio between current and prior-year admissions trends during seasonal transitions. Linearly extrapolating the ratio from the last two weeks captures this momentum, producing a forecast higher than the single-week ratio during ramp-up and lower during decline, reducing MAE vs both the parent (which lags) and the single-week ratio (which ignores trend).", "implementation_instructions": "In the short-lag branch (days_to_target <= 84): (1) Compute ratio_last = last_value / nearest_value(history, last_obs_date - 364d, window=7d). (2) Compute ratio_prev = prev_value / nearest_value(history, prev_obs_date - 364d, window=7d), where prev_obs is the second-to-last row. (3) If both ratios are valid (denominators > 0), extrapolated_ratio = 2 * ratio_last - ratio_prev, clip to [0.1, 10.0], prediction = extrapolated_ratio * target_prior. (4) If either prior-year value is missing or zero, fall back to single-week ratio (ratio_last * target_prior). (5) If target_prior is None, fall back to last_value. Stale branch unchanged. Required inputs: history.csv (>=2 rows), task.json. Fallback chain: 2-week extrapolation -> single-week ratio -> last_value. Deterministic; no randomness.", "rationale": "The parent's 3-week average (MAE 394) is worse than the single-week ratio (n016, MAE 334), indicating the ratio is trending rather than noisy. A trend extrapolation should outperform both by adapting to the direction of change.", "title": "Two-week ratio trend extrapolation", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-11"], "expected": "Short-lag branch taken (14 days <= 84); uses last two ratios for linear extrapolation; prediction is finite nonnegative and equals (2*ratio_last - ratio_prev)*178 where ratio_last=55/88=0.625 and ratio_prev=15/prior(2023-11-04)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 394.20546601099454. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-week smoothed ratio for short-lag weekly NY influenza hospital admissions.

Mechanism: When days_to_target <= 84 (short-lag branch), instead of using a
single-week ratio (last_value / base_prior), we average the ratio over the
last 3 weeks. For each of the last 3 rows, we find the nearest prior-year
value (date - 364 days) within 7 days. The smoothed ratio is
mean(current_3) / mean(prior_3), where prior_3 excludes missing values.
This reduces variance from single-week noise in the ratio estimate.

For days_to_target > 84 (stale branch), we use the prior-year analogue at
target_end_date - 364 days directly (same as parent).

Applicability: Requires at least 2 prior-year observations found for the
last 3 weeks and a valid target_prior for the multi-week branch. Falls back
to the parent's single-week ratio logic if fewer than 2 prior-year values
are found or target_prior is None. Final fallback is last_value.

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
        # Multi-week smoothed ratio branch (days_to_target <= 84)
        last_3 = history.tail(3)
        current_values = []
        prior_values = []

        for _, row in last_3.iterrows():
            current_values.append(float(row["admissions"]))
            prior_date = row["date"] - pd.Timedelta(days=364)
            prior_val = nearest_value(history, prior_date)
            if prior_val is not None:
                prior_values.append(prior_val)

        if len(prior_values) >= 2 and target_prior is not None:
            mean_current = np.mean(current_values)
            mean_prior = np.mean(prior_values)
            if mean_prior > 0:
                ratio = mean_current / mean_prior
                ratio = float(np.clip(ratio, 0.1, 10.0))
                prediction = ratio * target_prior
            else:
                # mean_prior is zero, fall back to single-week ratio
                base_prior_date = last_obs_date - pd.Timedelta(days=364)
                base_prior = nearest_value(history, base_prior_date)
                if base_prior is None or base_prior == 0 or target_prior is None:
                    prediction = last_value
                else:
                    ratio = last_value / base_prior
                    ratio = float(np.clip(ratio, 0.1, 10.0))
                    prediction = ratio * target_prior
        else:
            # Fallback to parent's single-week ratio logic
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
