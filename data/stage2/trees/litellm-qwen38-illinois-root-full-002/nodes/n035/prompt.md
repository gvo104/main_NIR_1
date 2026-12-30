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

sample_id: n035. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n016-d001", "hypothesis": "Averaging annual analogues across all available years at the target calendar position reduces forecast variance on the 7 long-lag origins compared to using a single year's value, which is especially beneficial when one season is atypical (e.g., the mild 2022-23 season with peak ~19).", "implementation_instructions": "Read history.csv and task.json. Compute target_lag_days. For target_lag_days > 30: (1) For offset in [1, 2, 3]: compute analogue_date = target_end_date - offset*365 days. Find the observation in df closest to analogue_date; if found, record its admissions value. (2) Collect all found values into a list (up to 3). (3) If the list is non-empty, prediction = mean of the list. (4) If the list is empty, prediction = last_obs (persistence fallback). For target_lag_days <= 30: use parent's damped ratio logic unchanged (analogue lookup, ratio, 0.5 damping, fallbacks). Clamp to max(0, prediction); if not finite, set 0. Write to ./working/prediction.json.", "rationale": "The long_lag case has 83 rows from 2022-10-01 to 2024-04-27, providing November data for both 2022 and 2023. The parent uses only the 2023 analogue (2023-11-18→72), discarding the 2022 November value. A 2-year mean would be more robust to a single atypical year.", "title": "Multi-Year Seasonal Average for Long Lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2023-04-29"], "expected": "Multi-year branch: at least 2 annual analogues found (2023-11-18→72 and a 2022-November value from the 83-row history); prediction is their arithmetic mean, not just 72"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 264.83850204453574. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Damped Seasonal Ratio (Blend with Persistence) for weekly Illinois influenza
hospital admissions.

Mechanism:
- For target_lag_days <= 30 (short lag):
  - Find analogue_at_target: admissions of the row closest to (target_end_date - 365 days)
  - Find analogue_at_last: admissions of the row closest to (last_date - 365 days)
  - If analogue_at_last > 5:
      ratio = analogue_at_target / analogue_at_last
      prediction = last_obs * (1.0 + 0.5 * (ratio - 1.0))
    This is a 50/50 blend of persistence (last_obs) and the full seasonal ratio
    (last_obs * ratio), reducing forecast variance while retaining partial
    seasonal signal.
  - Else (small/zero denominator fallback): prediction = last_obs (persistence)
- For target_lag_days > 30 (long lag):
  - prediction = analogue_at_target (annual analogue directly)
- Clamp to max(0, prediction).
- Fallback: if any analogue lookup fails (no rows), use last_obs.

Rationale: The persistence baseline (n000, MAE 275.23) outperforms the pure
seasonal ratio (n007, MAE 283.61), indicating the full-strength ratio introduces
net noise on the 28 short-lag origins. Damping the ratio by 0.5 pulls predictions
back toward the more stable persistence anchor while retaining partial seasonal
signal, expected to lower MAE on short-lag origins.

Check trace:
  target_end_date=2024-11-23, last_date=2024-11-09, last_obs=34, lag=14 days
  analogue_target_date = 2023-11-23 -> closest row 2023-11-25 -> 102
  analogue_last_date   = 2023-11-09 -> closest row 2023-11-11 -> 54
  54 > 5, ratio = 102/54 = 1.8889
  prediction = 34 * (1.0 + 0.5 * (1.8889 - 1.0)) = 34 * 1.4444 = 49.11
  (equivalently: 0.5*34 + 0.5*64.22 = 49.11)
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

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])

    target_lag_days = (target_end_date - last_date).days

    def find_analogue(target_date):
        """Return the admission value of the observation closest to target_date.
        Returns None if df is empty."""
        if len(df) == 0:
            return None
        date_diffs = (df["date"] - target_date).abs()
        idx = date_diffs.idxmin()
        return float(df["admissions"].iloc[idx])

    if target_lag_days <= 30:
        # Short lag: damped seasonal ratio
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_last_date = last_date - pd.Timedelta(days=365)

        analogue_at_target = find_analogue(analogue_target_date)
        analogue_at_last = find_analogue(analogue_last_date)

        if analogue_at_target is None or analogue_at_last is None:
            # Fallback: no rows available for analogue lookup
            prediction = last_obs
        elif analogue_at_last > 5:
            ratio = analogue_at_target / analogue_at_last
            prediction = last_obs * (1.0 + 0.5 * (ratio - 1.0))
        else:
            # Small/zero denominator: persistence fallback
            prediction = last_obs
    else:
        # Long lag (> 30 days): use annual analogue directly
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_at_target = find_analogue(analogue_target_date)

        if analogue_at_target is None:
            prediction = last_obs
        else:
            prediction = analogue_at_target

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
