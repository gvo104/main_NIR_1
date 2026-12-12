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

sample_id: n046. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n022-d000", "hypothesis": "For the 14-day-lag origins, a prior-year multiplier computed from one season can be noisy; using the median of all available prior-year multipliers for the same last-to-target window should reduce ratio variance and improve short-lag MAE when two or more historical multipliers exist.", "implementation_instructions": "Read task.json and history.csv, filter dates <= issue_date, sort by date. If no rows, write 0. Let last_date and last_val be the final row, and gap = target_end_date - last_date. For gap > 28: candidate = target_end_date - 364 days; use the nearest released observation within 7 days, tie later; if none, use the median of rows within 28 days of candidate; if none, use the overall median; if none, use 0. For gap <= 28: for offsets y=1,2,... while last_date - 364*y >= first_date - 7 days, find the nearest observation within 7 days of last_date - 364*y and of target_end_date - 364*y, tie later. If both exist and the denominator value is > 0, store the finite positive ratio target_val / last_val. If no ratios are stored, predict last_val. Otherwise compute the median stored ratio; if 0.25 <= median_ratio <= 4.0, predict last_val * median_ratio, otherwise predict last_val. Ensure the final value is finite and nonnegative; replace nonfinite or negative values with 0 before writing the required prediction file.", "rationale": "28 of 35 validation origins have target_lag_days 14, so the parent's short-lag ratio dominates MAE, and the fixed short_lag case contains the 2023-11-11=231 and 2023-11-25=459 prior-year pair.", "title": "Multi-year seasonal-ratio short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "short_lag enters the multi-year ratio branch and stores the 2023 ratio 459/231 approx 1.99; the output is finite nonnegative, and if that is the only stored ratio it equals 142*459/231 approx 282."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 471.82599557572183. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal-ratio short-lag with persistence fallback for weekly CA influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_observation_date).days
- If gap_days <= 28 (short-lag):
  - Compute prior-year reference dates: last_obs_py = last_obs_date - 364 days,
    target_py = target_end_date - 364 days.
  - Find the observation nearest to last_obs_py (within 7 days, tie-break toward later date) -> val_py_last.
  - Find the observation nearest to target_py (within 7 days, tie-break toward later date) -> val_py_target.
  - If both found and val_py_last > 0: ratio = val_py_target / val_py_last
    prediction = last_obs_val * ratio
  - If ratio > 5 or ratio < 0.2: fall back to persistence (last_obs_val).
  - If either prior-year value not found or val_py_last == 0: fall back to persistence (last_obs_val).
- If gap_days > 28 (long-lag):
  - Use prior-year same-week analogue (target_end_date - 364 days),
    finding the nearest observation within 7 days (ties broken toward later date).
    Fallback chain: median within 28 days of candidate, overall median, 0.

Applicability: For short-lag origins where the epidemic is in a ramp-up phase, the
prior-year week-over-week ratio captures the seasonal growth trajectory better than
persistence or averaging. The ratio scales the current level by the same growth factor
observed at the corresponding point in the prior epidemic season.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_obs(df, target_date, max_days=7):
    """Find the observation nearest to target_date within max_days.
    Tie-break: prefer later date. Returns None if no observation found."""
    diff = (df["date"] - target_date).abs()
    mask = diff <= pd.Timedelta(days=max_days)
    if not mask.any():
        return None
    candidates = df[mask].copy()
    candidates["dist"] = (candidates["date"] - target_date).abs()
    candidates = candidates.sort_values(["dist", "date"], ascending=[True, False])
    return float(candidates.iloc[0]["admissions"])


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        last_obs_val = float(df.iloc[-1]["admissions"])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Short-lag: seasonal ratio approach
            last_obs_py = last_obs_date - pd.Timedelta(days=364)
            target_py = target_end_date - pd.Timedelta(days=364)

            val_py_last = find_nearest_obs(df, last_obs_py, max_days=7)
            val_py_target = find_nearest_obs(df, target_py, max_days=7)

            if (
                val_py_last is not None
                and val_py_target is not None
                and val_py_last > 0
            ):
                ratio = val_py_target / val_py_last
                if 0.2 <= ratio <= 5.0:
                    prediction = last_obs_val * ratio
                else:
                    prediction = last_obs_val  # persistence fallback
            else:
                prediction = last_obs_val  # persistence fallback
        else:
            # Long-lag: prior-year same-week analogue
            cand = target_end_date - pd.Timedelta(days=364)

            diff = (df["date"] - cand).abs()
            mask_7 = diff <= pd.Timedelta(days=7)

            if mask_7.any():
                candidates = df[mask_7].copy()
                candidates["dist"] = (candidates["date"] - cand).abs()
                candidates = candidates.sort_values(
                    ["dist", "date"], ascending=[True, False]
                )
                prediction = float(candidates.iloc[0]["admissions"])
            else:
                # Fallback 1: median of rows within 28 days of cand
                mask_28 = (df["date"] - cand).abs() <= pd.Timedelta(days=28)
                if mask_28.any():
                    prediction = float(df.loc[mask_28, "admissions"].median())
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
