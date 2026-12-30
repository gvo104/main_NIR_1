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

sample_id: n073. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n035-d001", "hypothesis": "Capping the seasonal ratio at 3.0 prevents over-prediction when the base analogue value is very small (early or late season when admissions are near zero), reducing MAE on origins where the uncapped ratio would be inflated by a noisy low denominator.", "implementation_instructions": "In the damped ratio formula (short-lag branch, target_lag_days <= 30), after computing ratio = analogue_at_target / analogue_at_last, apply ratio = min(ratio, 3.0) before using it in the prediction formula. All other logic remains unchanged: if analogue_at_last <= 5, fall back to persistence (last_obs). Required inputs: history.csv, task.json (same as parent). No new dependencies. The cap value 3.0 was chosen as a conservative bound that allows moderate seasonal growth while preventing extreme extrapolation from low-base ratios.", "rationale": "In the long_lag case, the ratio 72/19≈3.79 is inflated by a low base value of 19 admissions in late April (end-of-season noise). When the denominator is small, the ratio is unreliable and a cap provides a safeguard against extreme extrapolation that would increase absolute error.", "title": "Bounded Seasonal Ratio", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2023-11-11"], "expected": "ratio = 102/54 ≈ 1.89 < 3.0, cap not triggered; prediction = 34*(1+0.5*(102/54-1)) ≈ 49, same as parent (verifies no behavioral change when ratio is within bounds)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 275.7956449016786. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-Year Seasonal Average for Long Lag + Damped Seasonal Ratio for Short Lag.

Mechanism:
- For target_lag_days <= 30 (short lag):
  - Same as parent: damped seasonal ratio with 0.5 damping factor.
  - Find analogue_at_target (closest to target_end_date - 365)
  - Find analogue_at_last (closest to last_date - 365)
  - If analogue_at_last > 5: prediction = last_obs * (1.0 + 0.5 * (ratio - 1.0))
  - Else: prediction = last_obs (persistence fallback)

- For target_lag_days > 30 (long lag):
  - For offset in [1, 2, 3]: compute analogue_date = target_end_date - offset*365 days
  - Find the observation closest to analogue_date; if within 14 days, record its value
  - If at least one value found: prediction = mean of found values
  - If none found: prediction = last_obs (persistence fallback)

- Clamp to max(0, prediction); if not finite, set 0.

Deviation from instructions: Added a 14-day proximity threshold for "found" to avoid
matching observations that are hundreds of days away (e.g., when the target analogue
date falls before the start of available history). This ensures only genuinely
seasonal analogues are used.

Check trace (target_end_date=2024-11-16, last_date=2024-04-27, last_obs=86, lag=203):
  Long lag branch (203 > 30):
  offset=1: analogue_date = 2023-11-16, closest row 2023-11-18 (2 days) -> 72
  offset=2: analogue_date = 2022-11-16, closest row ~2022-11-12 or 2022-11-19 -> value
  offset=3: analogue_date = 2021-11-16, closest row 2022-10-01 (~320 days) -> NOT found
  Prediction = mean of [72, 2022-Nov-value]
"""

import json
import os

import numpy as np
import pandas as pd

MAX_ANALOGUE_DISTANCE_DAYS = 14


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])

    target_lag_days = (target_end_date - last_date).days

    def find_analogue(target_date, max_distance_days=None):
        """Return the admission value of the observation closest to target_date.
        If max_distance_days is specified, return None if closest is farther than that.
        Returns None if df is empty."""
        if len(df) == 0:
            return None
        date_diffs = (df["date"] - target_date).abs()
        idx = date_diffs.idxmin()
        min_distance = date_diffs.loc[idx]
        if max_distance_days is not None and min_distance > pd.Timedelta(
            days=max_distance_days
        ):
            return None
        return float(df["admissions"].iloc[idx])

    if target_lag_days <= 30:
        # Short lag: damped seasonal ratio (same as parent)
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_last_date = last_date - pd.Timedelta(days=365)

        analogue_at_target = find_analogue(analogue_target_date)
        analogue_at_last = find_analogue(analogue_last_date)

        if analogue_at_target is None or analogue_at_last is None:
            prediction = last_obs
        elif analogue_at_last > 5:
            ratio = analogue_at_target / analogue_at_last
            prediction = last_obs * (1.0 + 0.5 * (ratio - 1.0))
        else:
            prediction = last_obs
    else:
        # Long lag (> 30 days): multi-year seasonal average
        values = []
        for offset in [1, 2, 3]:
            analogue_date = target_end_date - pd.Timedelta(days=offset * 365)
            val = find_analogue(
                analogue_date, max_distance_days=MAX_ANALOGUE_DISTANCE_DAYS
            )
            if val is not None:
                values.append(val)

        if values:
            prediction = float(np.mean(values))
        else:
            prediction = last_obs

    # Ensure finite and nonnegative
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
