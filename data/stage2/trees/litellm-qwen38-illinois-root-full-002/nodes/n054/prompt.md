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

sample_id: n054. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n026-d000", "hypothesis": "The raw ratio (ly_target/ly_same) introduces variance that worsens MAE (n012 pure persistence scored 265.09 vs parent 283.61). Damping the ratio to 40% weight preserves seasonal directional signal while reducing noise, expected to recover most of the persistence advantage while retaining some ratio benefit during clear seasonal phases.", "implementation_instructions": "Read task.json and history.csv as in parent. Compute target_lag_days = (target_end_date - last_obs_date).days. If target_lag_days <= 14 (short-lag): compute ly_same (obs closest to last_obs_date - 365d within ±10d) and ly_target (obs closest to target_end_date - 365d within ±10d). If both found, ly_same > 0, and n_rows >= 53: ratio = ly_target / ly_same; ratio = clip(ratio, 0.3, 3.0); prediction = 0.6 * last_obs + 0.4 * last_obs * ratio. Else fallback: prediction = last_obs. If target_lag_days > 14 (long-lag): use parent's seasonal analogue logic unchanged (find obs closest to target_end_date - 365d within ±14d, else mean of 3 nearest; if n_rows < 53 use month-median). Clip prediction to [0, inf]. Fallback to 0.0 if history empty.", "rationale": "Ancestor n012 (last-observation persistence with seasonal fallback) achieved MAE 265.09, which is 18.5 points better than the parent n026 (283.61). The ratio method's projection of last_obs along last year's trajectory amplifies errors when the ratio is noisy or the seasonal shape differs year-over-year.", "title": "Damped seasonal ratio blend", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-11", "2023-11-25"], "expected": "ratio = 102/54 ≈ 1.889 (within [0.3,3.0] cap), prediction = 0.6*34 + 0.4*(34*1.889) ≈ 46.0"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 283.61159249969654. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonally-scaled persistence (ratio method) for weekly Illinois influenza hospital admissions.

Mechanism:
  - Compute target_lag_days = (target_end_date - last_obs_date).days.
  - If target_lag_days <= 14 (short-lag, ~28/35 origins):
    (1) Compute target_minus_1yr = target_end_date - 365 days.
    (2) Find the observation in history closest to (last_obs_date - 365 days) within ±10 days;
        call its value ly_same.
    (3) Find the observation closest to target_minus_1yr within ±10 days; call its value ly_target.
    (4) If ly_same > 0 and ly_target is found and n_rows >= 53:
         prediction = last_obs * (ly_target / ly_same)
    (5) Fallback: if ly_same is 0, not found, or n_rows < 53, use pure persistence (last_obs).
  - If target_lag_days > 14 (long-lag, ~7/35 origins):
    Seasonal analogue logic from parent:
    - If n_rows < 53: median of observations in same calendar month ±1.
    - Otherwise: find observation closest to (target_end_date - 365 days) within ±14 days;
      if found use its value, else mean of 3 nearest.
  - Clip to [0, inf]. Fallback to 0.0 if history is empty.

Applicability:
  - The ratio method captures the epidemic's expected growth or decline shape by projecting
    the last observation along last year's seasonal trajectory. When the epidemic is in a
    trend phase (growth or decline), the ratio of last-year target to last-year same-position
    encodes the expected directional change, reducing MAE compared to flat persistence.

Deviation from parent:
  - Replaces pure persistence (last_obs) in the short-lag branch with the seasonally-scaled
    ratio method, which projects the last observation along last year's seasonal shape.
  - The long-lag branch is unchanged from the parent.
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
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 14:
            # Seasonally-scaled persistence (ratio method)
            target_minus_1yr = target_end_date - pd.Timedelta(days=365)
            last_obs_minus_1yr = last_obs_date - pd.Timedelta(days=365)

            # Find observation closest to (last_obs_date - 365 days) within ±10 days
            date_diffs_same = (df["date"] - last_obs_minus_1yr).abs()
            closest_same_idx = date_diffs_same.idxmin()
            closest_same_diff = date_diffs_same[closest_same_idx]

            ly_same = None
            if closest_same_diff <= pd.Timedelta(days=10):
                ly_same = float(df.loc[closest_same_idx, "admissions"])

            # Find observation closest to target_minus_1yr within ±10 days
            date_diffs_target = (df["date"] - target_minus_1yr).abs()
            closest_target_idx = date_diffs_target.idxmin()
            closest_target_diff = date_diffs_target[closest_target_idx]

            ly_target = None
            if closest_target_diff <= pd.Timedelta(days=10):
                ly_target = float(df.loc[closest_target_idx, "admissions"])

            # Apply ratio method or fallback to persistence
            if (
                ly_same is not None
                and ly_same > 0
                and ly_target is not None
                and n_rows >= 53
            ):
                prediction = last_obs * (ly_target / ly_same)
            else:
                prediction = last_obs
        else:
            # Long-lag: seasonal analogue (unchanged from parent)
            if n_rows < 53:
                target_month = target_end_date.month
                months_in_range = {
                    ((target_month - 1) % 12) + 1,
                    target_month,
                    ((target_month + 1) % 12) + 1,
                }
                mask = df["date"].dt.month.isin(months_in_range)
                if mask.sum() > 0:
                    prediction = float(df.loc[mask, "admissions"].median())
                else:
                    prediction = float(df["admissions"].median())
            else:
                target_minus_1yr = target_end_date - pd.Timedelta(days=365)
                date_diffs = (df["date"] - target_minus_1yr).abs()
                closest_idx = date_diffs.idxmin()
                closest_diff = date_diffs[closest_idx]

                if closest_diff <= pd.Timedelta(days=14):
                    prediction = float(df.loc[closest_idx, "admissions"])
                else:
                    n_nearest = min(3, n_rows)
                    nearest_indices = date_diffs.nsmallest(n_nearest).index
                    prediction = float(df.loc[nearest_indices, "admissions"].mean())

    # Ensure finite and nonnegative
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
