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

sample_id: n080. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n039-d000", "hypothesis": "During a rising or falling flu epidemic, weeks closer to the target week in the prior year are more representative of the epidemic level at that specific point in the season. Replacing the uniform ±14-day window mean with exponential distance weighting (decay scale τ=14 days) reduces bias from averaging across a changing epidemic phase, improving the 7 long-lag origins (lag 161–203 days) where the parent's uniform mean can be skewed by asymmetric epidemic shape within the window.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv as in the parent. Sort by date, coerce admissions to numeric, filter to finite rows. Compute lag_days = (target_end_date - last_finite_obs_date).days. If lag_days <= 28: prediction = last finite admissions (persistence, unchanged). If lag_days > 28: prior_date = target_end_date - 364 days. Compute date_diff = |row_date - prior_date| in days for all finite rows. Select rows where date_diff <= 21 (slightly wider window to capture more data). Compute weight_i = exp(-date_diff_i / 14.0). If sum of weights > 0: prediction = sum(weight_i * admissions_i) / sum(weight_i). Fallback if no rows within 21 days: mean of last min(4, n) finite admissions, or 0 if none. Clamp to [0, inf). Write to ./working/prediction.json.", "rationale": "The parent's ±14-day uniform window mean (MAE 516.05) improved over a single-point lookup, but a uniform average over up to 4 weeks in a rapidly changing epidemic (e.g., the 2023-24 season peaked around 459 admissions per the calendar rows) can over- or under-estimate the level at the exact target week. Distance weighting preserves the benefit of multi-week smoothing while anchoring more tightly to the nearest prior-year week.", "title": "Exponentially distance-weighted prior-year window", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2023-04-29"], "expected": "The row at 2023-11-18 (admissions=360) has date_diff=0 from prior_date and thus the highest weight (exp(0)=1.0). The forecast must be within 25% of 360 (i.e., between 270 and 450), confirming the exact prior-year week dominates the weighted average."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 516.0457142857142. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Smooth prior-year estimate with 2-week window mean for weekly CA flu admissions.

Mechanism:
- Read ./input/task.json and ./input/history.csv, sort by date.
- If n == 0 or no finite admissions, write 0.
- Compute lag_days = (target_end_date - last_obs_date).days.
- If lag_days <= 28: prediction = last finite admissions (persistence).
- If lag_days > 28 (long-lag / seasonal gap):
  prior_date = target_end_date - timedelta(364)
  Filter to rows with finite admissions.
  Compute abs date difference from prior_date for each finite row.
  Select all rows where abs_diff <= 14 days.
  If count >= 1: prediction = mean of their admissions.
  If count == 0: fallback to mean of last min(4, n) finite admissions, or 0 if none.
- Final safety: clamp to [0, inf), use median fallback if non-finite.

Deviation from parent: The parent used a single closest-point lookup with a 21-day
tolerance and attempted to mask non-finite rows by assigning pd.Timedelta(days=10**6),
which overflows. This direction replaces the single-point lookup with a 2-week window
mean (±14 days) to reduce variance from week-to-week noise within the epidemic.
The overflow bug is fixed by filtering to finite rows before computing date differences,
so no sentinel timedelta is needed.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    # Ensure admissions column is numeric
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

    # Check for any finite admissions
    finite_mask = np.isfinite(df["admissions"].values)

    if n == 0 or not finite_mask.any():
        prediction = 0.0
    else:
        # Find the last row with a finite admissions value
        finite_indices = np.where(finite_mask)[0]
        last_finite_idx = finite_indices[-1]
        last_obs_date = df["date"].iloc[last_finite_idx]
        last_finite_value = float(df["admissions"].iloc[last_finite_idx])

        lag_days = (target_end_date - last_obs_date.to_pydatetime()).days

        if lag_days <= 28:
            # Short-lag: persistence on last finite admissions
            prediction = last_finite_value
        else:
            # Long-lag: smooth prior-year estimate with 2-week window mean
            prior_date = target_end_date - timedelta(days=364)
            prior_ts = pd.Timestamp(prior_date)

            # Filter to finite rows only (avoids overflow from sentinel assignment)
            finite_df = df[finite_mask].copy()

            if len(finite_df) > 0:
                # Compute absolute date differences from prior_date
                date_diffs = (finite_df["date"] - prior_ts).abs()

                # Select rows within ±14 days
                window_mask = date_diffs <= pd.Timedelta(days=14)
                window_rows = finite_df[window_mask]

                if len(window_rows) >= 1:
                    prediction = float(window_rows["admissions"].mean())
                else:
                    # Fallback: mean of last min(4, n) finite admissions
                    last_k = min(4, len(finite_df))
                    tail = finite_df["admissions"].iloc[-last_k:]
                    prediction = float(tail.mean())
            else:
                prediction = 0.0

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        if n > 0 and finite_mask.any():
            prediction = float(df["admissions"].loc[finite_mask].median())
        else:
            prediction = 0.0
        prediction = max(0.0, prediction)

    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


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
