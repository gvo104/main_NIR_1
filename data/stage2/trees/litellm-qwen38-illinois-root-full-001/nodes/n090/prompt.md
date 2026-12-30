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

sample_id: n090. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n044-d000", "hypothesis": "The parent's 3-week smoothing introduces bias by mixing weeks from different seasonal phases. Reverting to a single-week ratio (n021, MAE 268.19) and blending 70/30 with the last observation should reduce MAE below both the parent (311.20) and pure persistence (275.23) by capturing seasonal level while anchoring to the current value when the ratio is noisy.", "implementation_instructions": "1. Read task.json and history.csv; filter to date <= issue_date. 2. Compute gap = (target_end_date - last_date).days. 3. If gap <= 21: compute prior_val = value at (last_date - 364d) with 3-day tolerance; target_prior = value at (target_end_date - 364d) with 3-day tolerance. If prior_val > 0 and target_prior > 0: ratio = clip(last_val/prior_val, 0.25, 4.0); prediction = 0.7 * target_prior * ratio + 0.3 * last_val. Else fallback to last_val. 4. If gap > 21: prediction = target_prior if available and >= 0, else last_val. 5. Clamp to max(0, prediction). Fallback: if any prerequisite value is missing or zero, use last_val. If history is empty, output 0.0.", "rationale": "n021 (single-week ratio, MAE 268.19) outperforms both the parent n044 (3-week smoothed, MAE 311.20) and the persistence baseline (MAE 275.23), showing the 3-week window is harmful and a blend with persistence can add robustness when the ratio denominator is small.", "title": "Single-week ratio blended with persistence", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Prediction is a convex blend of 34 (persistence) and ~64 (102*34/54), yielding a value strictly between 34 and 64"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 311.19728773658767. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-week smoothed seasonal ratio forecaster for weekly Illinois influenza hospital admissions.

Mechanism: Instead of computing a single seasonal ratio from the last observation,
this implementation averages the 52-week seasonal ratio over the last 3 available
weeks. For each of the 3 most recent weeks (last_date, last_date - 7, last_date - 14),
it computes the ratio of the current week's value to the same week 364 days prior.
The mean of available ratios (where both values exist and prior > 0) is clipped to
[0.25, 4] and applied to the previous-year target value.

For short gaps (<=21 days between last observation and target end date), the smoothed
seasonal ratio captures the current season's relative strength versus last year with
reduced single-week noise. For large gaps (>21 days), the previous-year target value
is used directly since recent observations are from a different season.

Applicability: Most effective for the 28 fourteen-day origins where the last
observation is one week before the target. The 364-day offset preserves day-of-week
alignment. Falls back to last observation value when prior-year data is unavailable
or zero.

Deviation: None from the planner direction. The implementation follows the specified
formula exactly: for i in range(3), compute ratio_i = val_i / prior_i where both
exist and prior_i > 0; prediction = target_prior * clip(mean(ratios), 0.25, 4.0)
for short gaps; prediction = target_prior for large gaps.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    task_path = "./input/task.json"
    with open(task_path, "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    history_path = "./input/history.csv"
    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only observations published by issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Handle edge case: empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Build date -> value mapping
    date_to_val = {}
    for _, row in df.iterrows():
        date_to_val[row["date"]] = float(row["admissions"])

    all_dates = df["date"].tolist()
    last_date = all_dates[-1]
    last_val = date_to_val[last_date]

    # Helper: get value at a target date with nearest-within-3-days tolerance
    def get_value(target_date):
        """Get value at target_date, allowing nearest within 3 days."""
        if target_date in date_to_val:
            return date_to_val[target_date]
        best_val = None
        best_dist = 4  # must be <= 3
        for d in all_dates:
            dist = abs((d - target_date).days)
            if dist <= 3 and dist < best_dist:
                best_dist = dist
                best_val = date_to_val[d]
        return best_val

    # Compute gap in days
    gap = (target_end_date - last_date).days

    # Compute target_prior: value at target_end_date - 364 days
    target_prior_date = target_end_date - pd.Timedelta(days=364)
    target_prior = get_value(target_prior_date)

    # Fallback function
    def fallback():
        if last_val is not None and np.isfinite(last_val):
            return max(0.0, float(last_val))
        return 0.0

    if gap <= 21:
        # Short-lag branch: multi-week smoothed seasonal ratio
        ratios = []
        for i in range(3):
            date_i = last_date - pd.Timedelta(days=7 * i)
            val_i = get_value(date_i)
            prior_i_date = date_i - pd.Timedelta(days=364)
            prior_i = get_value(prior_i_date)
            if val_i is not None and prior_i is not None and prior_i > 0:
                ratios.append(val_i / prior_i)

        if len(ratios) >= 1 and target_prior is not None and target_prior > 0:
            mean_ratio = float(np.mean(ratios))
            mean_ratio = float(np.clip(mean_ratio, 0.25, 4.0))
            prediction = target_prior * mean_ratio
        else:
            prediction = last_val
    else:
        # Large gap branch: use previous-year target directly
        if target_prior is not None and target_prior >= 0:
            prediction = target_prior
        else:
            prediction = last_val

    # Clamp to finite nonnegative
    if not np.isfinite(prediction):
        prediction = fallback()
    prediction = max(0.0, float(prediction))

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
