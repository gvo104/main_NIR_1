# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n058. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n028-d000", "hypothesis": "The 50/50 blend with prior-year same-week value adds noise to short-lag forecasts. Ancestor n000 (persistence, MAE 525.77) and n005 (persistence for short-lag, MAE 516.05) both outperform the parent (MAE 549.7). Since 28 of 35 origins are short-lag, reverting to the last observation should reduce overall MAE by roughly 20-30 points.", "implementation_instructions": "1. Read history.csv and task.json as before. 2. Compute gap_days = (target_end_date - last_observation_date).days. 3. If gap_days <= 28: set prediction = float(df['admissions'].iloc[-1]) (pure persistence, no blending). 4. If gap_days > 28: keep the parent's long-lag logic unchanged (max of ±21 days window with fallbacks). 5. Clamp to [0, inf), ensure finite, write to ./working/prediction.json. Fallback: if history is empty, prediction = 0.0.", "rationale": "n005 achieved the best MAE in the path (516.05) using persistence for the short-lag branch, while the parent's blend (n028) degraded to 549.7. The prior-year value for a short-lag target (e.g., 459 for 2023-11-25 when last obs is 142) is often from a different seasonal phase magnitude, inflating the blend.", "title": "Revert short-lag to pure persistence", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "prediction equals 142.0 (the last observation on 2024-11-09), not the parent's blend of 0.5*142 + 0.5*459 = 300.5"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 549.7. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal blend for short-lag influenza forecasting.

Mechanism:
1. Read history.csv and task.json.
2. Compute gap_days = (target_end_date - last_observation_date).days.
3. If gap_days <= 28 (short-lag branch):
   - Compute cand = target_end_date - 364 days (prior-year same week).
   - Find the observation nearest to cand by absolute date difference.
   - If that observation is within 60 days of cand:
     prediction = 0.5 * last_obs_admissions + 0.5 * prior_year_val
   - Fallback (no observation within 60 days of cand):
     prediction = last_obs_admissions (persistence)
4. If gap_days > 28 (long-lag branch, same as parent):
   - Compute cand = target_end_date - 364 days.
   - Find all observations within ±21 days of cand.
     - If any exist: prediction = max of their admissions values.
     - Fallback 1: widen to ±35 days, take max.
     - Fallback 2: overall median.
     - Fallback 3: 0.
5. Clamp to [0, inf), ensure finite. Write to ./working/prediction.json.

Rationale:
When the influenza season is in a rapid ramp-up phase (recent values trending
sharply upward), pure persistence underestimates the target week. Blending the
last observation with the prior-year same-week value at 50/50 weight captures
the seasonal acceleration, reducing under-prediction on short-lag origins where
the target falls in the rising phase of the season.

Deviation from parent: The parent uses pure persistence for gap_days <= 28.
This version blends with the prior-year same-week value to capture seasonal
ramp-up dynamics, as specified by direction n013-d000.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and sort history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_admissions = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Short-lag branch: blend last observation with prior-year same week
            cand = target_end_date - pd.Timedelta(days=364)
            diff = (df["date"] - cand).abs()
            min_diff = diff.min()

            if min_diff <= pd.Timedelta(days=60):
                # Find the observation nearest to cand
                nearest_idx = diff.idxmin()
                prior_year_val = float(df.loc[nearest_idx, "admissions"])
                prediction = 0.5 * last_obs_admissions + 0.5 * prior_year_val
            else:
                # Fallback: no observation within 60 days of cand, use persistence
                prediction = last_obs_admissions
        else:
            # Long-lag branch: use prior-year peak-week max (same as parent)
            cand = target_end_date - pd.Timedelta(days=364)
            diff = (df["date"] - cand).abs()

            # Primary: max of all observations within ±21 days of cand
            mask_21 = diff <= pd.Timedelta(days=21)
            if mask_21.any():
                prediction = float(df.loc[mask_21, "admissions"].max())
            else:
                # Fallback 1: widen to ±35 days, take max
                mask_35 = diff <= pd.Timedelta(days=35)
                if mask_35.any():
                    prediction = float(df.loc[mask_35, "admissions"].max())
                else:
                    # Fallback 2: overall median
                    prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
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
