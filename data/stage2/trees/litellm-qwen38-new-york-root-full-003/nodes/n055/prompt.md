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

sample_id: n055. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n026-d001", "hypothesis": "Recent influenza seasons are more predictive of the upcoming season than older ones due to evolving viral strains and waning population immunity. Exponentially weighting the multi-year seasonal average with half-life ~2.3 years (decay rate 0.3 per year) makes the long-lag forecast more responsive to the most recent seasonal regime, reducing MAE on the 7 long-lag origins.", "implementation_instructions": "Read task.json and history.csv. For long-lag (lag_days > 28): (1) For k = 1 to 10, find the row closest to target_end_date - 364*k within ±14 days; collect (k, value) pairs. Stop when target_end_date - 364*k is before min_date - 14 days. (2) If no values found, forecast = median of all admissions. (3) Otherwise, compute weights w_k = exp(-0.3 * k) for each found value. (4) forecast = sum(w_k * val_k) / sum(w_k). (5) Clip to [0, inf], ensure finite. For short-lag: keep parent's seasonal ratio unchanged. Required inputs: history.csv, task.json. Fallback: if zero values found, use median of all admissions; if denominator (sum of weights) is zero, use median.", "rationale": "In the long_lag case, the k=1 reference (2023-11-18, value 123) is the most recent same-week observation and should carry the most predictive weight. The parent's unweighted mean treats it equally with potentially 1-2 older years, diluting the signal from the most recent seasonal pattern.", "title": "Exponentially-weighted multi-year seasonal average for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2023-04-29"], "expected": "k=1 value is 123 (from 2023-11-18); with weight w_1=exp(-0.3)≈0.74 vs w_2=exp(-0.6)≈0.55, the weighted average is pulled toward 123 relative to the unweighted mean of all found values"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 316.11468644367756. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal analogue ratio for short-lag origins with multi-year seasonal average for long-lag origins.

Mechanism:
- Read task.json and history.csv.
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28:
  (1) Compute swly_date = target_end_date - 364 days.
  (2) Find the row in history closest to swly_date within ±7 days; call its value swly_val.
  (3) Find the row in history closest to swly_date + 7 days within ±7 days; call its value next_val.
  (4) If swly_val > 0 and next_val is found: forecast = (last_observed / swly_val) * next_val.
  (5) Fallback: if swly_val is 0 or not found, or next_val not found, use persistence (last_observed).
- If lag_days > 28: multi-year seasonal average (for k=1..10, find closest row to
  target_end_date - 364k within ±14 days, mean all found values; fallback to median).
- Clip to [0, inf]. Ensure finite.

Applicability: For short-lag origins where the season is in a growth or decline phase,
the ratio of current season intensity to last year's same-week value captures the shape
of the seasonal trajectory better than flat persistence. For long-lag origins, averaging
the same calendar-week value across all available years reduces variance from year-to-year
fluctuation.

Deviation from parent: The parent used simple persistence (last observed value) for
short-lag origins. This replaces that with a seasonal analogue ratio that scales last
year's forward trajectory by the current season's relative intensity, which should
better capture directional movement during seasonal transitions.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_value(df, target_date, max_days=7):
    """Find the admissions value from the row closest to target_date within max_days.
    Returns None if no row is within the tolerance."""
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=max_days)
    if not mask.any():
        return None
    idx = date_diffs[mask].idxmin()
    return float(df.loc[idx, "admissions"])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_observed_date = df["date"].max()
    last_observed = float(df["admissions"].iloc[-1])

    # Compute lag in days
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 28:
        # Short lag: seasonal analogue ratio
        swly_date = target_end_date - pd.Timedelta(days=364)
        next_week_date = swly_date + pd.Timedelta(days=7)

        swly_val = find_closest_value(df, swly_date, max_days=7)
        next_val = find_closest_value(df, next_week_date, max_days=7)

        if swly_val is not None and swly_val > 0 and next_val is not None:
            forecast = (last_observed / swly_val) * next_val
        else:
            # Fallback: persistence
            forecast = last_observed
    else:
        # Long lag: multi-year seasonal average
        values = []
        min_date = df["date"].min()

        k = 1
        while k <= 10:
            ref_k = target_end_date - pd.Timedelta(days=364 * k)

            if (min_date - ref_k).days > 14:
                break

            date_diffs = (df["date"] - ref_k).abs()
            mask = date_diffs <= pd.Timedelta(days=14)

            if mask.any():
                idx = date_diffs[mask].idxmin()
                values.append(float(df.loc[idx, "admissions"]))

            k += 1

        if values:
            forecast = float(np.mean(values))
        else:
            forecast = float(df["admissions"].median())

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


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
