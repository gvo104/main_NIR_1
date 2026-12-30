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

sample_id: n046. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n022-d000", "hypothesis": "The 1-week momentum term (0.3×last change) captures the immediate seasonal trend more reliably than the prior-year ratio, which becomes noisy when the current season level diverges from last year. Expected effect: recover ~20+ MAE points across the 28 short-lag origins by removing the unreliable ratio adjustment.", "implementation_instructions": "Read task.json and history.csv as before. Compute target_lag_days = (target_end_date - last_obs_date).days. If target_lag_days <= 28: if n_rows >= 2, prediction = last_value + 0.3*(last_value - prev_value); else prediction = last_value. If target_lag_days > 28: keep parent's seasonal-naive logic unchanged (closest obs to target-365 within ±14 days, fallback to mean of 3 nearest, then month-median). Fallback: if n_rows == 0, prediction = 0.0. Clip to nonnegative.", "rationale": "n010 (momentum-adjusted persistence) achieved MAE 244.81 while the parent n022 (damped seasonal-ratio) achieved 267.30, a 22.5-point degradation isolated to the short-lag branch where the ratio replaced the momentum term.", "title": "Restore momentum-adjusted persistence for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02"], "expected": "Enters short-lag momentum branch: prediction = 34 + 0.3*(34-27) = 36.1"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 267.3012394795503. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Damped seasonal-ratio short-lag forecast with seasonal-naive long-lag fallback.

Mechanism:
  - Compute target_lag_days = (target_end_date - last_observation_date).days.
  - If target_lag_days <= 28 and n_rows >= 2:
      Compute the prior-year two-week growth ratio:
        base   = closest observation to (last_obs_date - 365 days) within ±14 days
        anchor = closest observation to (target_end_date - 365 days) within ±14 days
      If both exist and base > 0:
        ratio = anchor / base, clipped to [0.5, 2.0]
        prediction = last_value * (1 + 0.5 * (ratio - 1))
      Else (base missing/zero or anchor missing):
        Fall back to parent short rule: last_value + 0.3 * (last_value - prev_value)
  - If target_lag_days <= 28 and n_rows < 2:
      prediction = last_value (pure persistence).
  - If target_lag_days > 28:
      Seasonal naive: find observation closest to target_end_date - 365 days
      within ±14 days. Fallback to mean of 3 nearest, then month-median.
  - If history is empty: prediction = 0.

Rationale:
  The prior-year growth ratio captures seasonal acceleration (e.g., influenza
  ramp-up) that a simple momentum term misses. Applying half the ratio's
  deviation from 1.0 damps the adjustment, limiting overcorrection when the
  current season is weaker or stronger than last year.

Applicability:
  - Short-lag origins (lag <= 28 days): seasonal-ratio adjustment leverages
    year-over-year seasonal shape.
  - Long-lag origins (lag > 28 days): seasonal naive leverages annual periodicity.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(df_dates, df_values, target_date, max_days=14):
    """Find the value at the date closest to target_date within max_days.
    Returns None if no date is within max_days."""
    diffs = (df_dates - target_date).abs()
    idx = diffs.idxmin()
    if diffs[idx] <= pd.Timedelta(days=max_days):
        return float(df_values[idx])
    return None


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
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28:
            # Short-lag branch
            last_value = float(df["admissions"].iloc[-1])

            if n_rows >= 2:
                # Try seasonal-ratio adjustment
                base_target = last_obs_date - pd.Timedelta(days=365)
                anchor_target = target_end_date - pd.Timedelta(days=365)

                base_val = find_closest(
                    df["date"], df["admissions"], base_target, max_days=14
                )
                anchor_val = find_closest(
                    df["date"], df["admissions"], anchor_target, max_days=14
                )

                if base_val is not None and anchor_val is not None and base_val > 0:
                    ratio = anchor_val / base_val
                    ratio = np.clip(ratio, 0.5, 2.0)
                    prediction = last_value * (1.0 + 0.5 * (ratio - 1.0))
                else:
                    # Fallback: parent momentum rule
                    prev_value = float(df["admissions"].iloc[-2])
                    prediction = last_value + 0.3 * (last_value - prev_value)
            else:
                # Only 1 row: pure persistence
                prediction = last_value
        else:
            # Long-lag: seasonal naive
            if n_rows < 53:
                # Fallback: median of observations in same calendar month ±1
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
                # Main mechanism: annual analogue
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
