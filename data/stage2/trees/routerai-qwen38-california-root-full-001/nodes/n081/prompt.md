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

sample_id: n081. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n039-d001", "hypothesis": "The last single observation for short-lag (lag=14 days) is susceptible to single-week reporting noise or transient spikes in admissions. Replacing persistence with the median of the last 3 finite observations reduces variance from isolated anomalies while remaining close to the last value when the series is stable. Expected benefit: small MAE reduction across the 28 short-lag origins, which dominate the overall score.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv as in the parent. Sort by date, coerce admissions to numeric, filter to finite rows. Compute lag_days = (target_end_date - last_finite_obs_date).days. If lag_days <= 28: take the last min(3, n_finite) finite admissions values and set prediction = their median (use numpy.median). If n_finite == 1, median equals that single value (reduces to persistence). If n_finite == 0, prediction = 0. If lag_days > 28: use the parent's ±14-day uniform window mean with the same fallback (mean of last min(4,n) finite, or 0). Clamp to [0, inf). Write to ./working/prediction.json.", "rationale": "In the short_lag fixed input, the last three values are 130, 89, 142 (median=130 vs last=142, a 9% difference). The 3-week OLS slope (MAE 541) and seasonal ratio (MAE 589) were both worse than persistence (MAE 526), confirming that trend and seasonal signals are unreliable at this horizon. The median of 3 is a minimal robustness improvement that does not introduce a trend component.", "title": "Median-of-last-3 short-lag with outlier guard", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "The last three finite admissions values are 130, 89, 142. Their median is 130. The forecast must equal exactly 130.0, confirming the median-of-last-3 branch is taken instead of pure persistence (which would give 142)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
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
