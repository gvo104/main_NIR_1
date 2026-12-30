# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n068. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n033-d000", "hypothesis": "The epidemic's recent trajectory (acceleration or decay) contains predictive information that a fixed median of 3 weeks discards. An EWMA with alpha=0.5 (half-life 1 week) over the last 6 observations weights the most recent value most heavily, capturing momentum. Expected effect: lower MAE on short-lag origins where the epidemic is in a rapid growth or decay phase, because the forecast tracks the current direction rather than averaging over a stale window.", "implementation_instructions": "1. Read history.csv and task.json as in the parent. 2. Compute the seasonal reference exactly as the parent (median of observations within ±14 days of target_end_date - 365; fallback to median of last min(12,n) observations). 3. Determine short-lag: (target_end_date - last_obs_date).days <= 28. 4. If short-lag: compute EWMA with alpha=0.5 over the last min(6, n) observations in chronological order. Initialize with the first of these observations, then ewma_t = 0.5 * x_t + 0.5 * ewma_{t-1}. Use this EWMA value as the recent level. Forecast = 0.7 * seasonal_reference + 0.3 * ewma_value. 5. If long-lag: forecast = seasonal_reference (unchanged from parent). 6. Fallback: if n=0, prediction=0. If n=1, EWMA equals that single value. 7. Clamp to finite nonnegative. Write to ./working/prediction.json.", "rationale": "In the short_lag fixed input, recent values show clear acceleration (2, 79, 46, 63, 95, 182), yet the parent's median of last 3 (median of 46, 63, 95 = 63) substantially underweights the most recent spike of 182. The EWMA of the same sequence with alpha=0.5 yields approximately 128, nearly doubling the recent-level component and producing a higher, more momentum-consistent forecast.", "title": "EWMA momentum blend", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "EWMA over last 6 obs [2,79,46,63,95,182] with alpha=0.5 yields ~128 (vs parent's median-of-3 = 63); forecast = 0.7*480.5 + 0.3*128 ≈ 374.8, which is greater than the parent's 355.3, confirming the branch takes the higher-momentum path."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 360.2585714285715. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal reference blended with recent level for short-lag origins.

Mechanism:
1. Compute the prior-year target date (target_end_date - 365 days).
2. Find all observations whose date falls within ±14 days of this prior-year target.
   The seasonal reference is the median of those observations' admissions values.
   Fallback: if no observations fall within ±14 days, use the median of the last min(12, n) observations.
3. Determine if this is a short-lag origin: check if (target_end_date - last_observation_date).days <= 28.
4. If short-lag: compute recent_median = median of the last 3 observations (or all available if fewer than 3).
   Compute blend = 0.7 * seasonal_reference + 0.3 * recent_median.
5. If long-lag (gap > 28 days): use seasonal_reference alone.
6. Ensure output is finite and nonnegative.

Rationale: For origins where the last observation is within 28 days of the target,
the recent observations reflect the current epidemic level, which may differ from
the prior-year level due to inter-annual variation in epidemic intensity. A weighted
blend hedges between the two signals, expected to lower MAE on short-lag origins
where the current level deviates from the prior-year reference.

Deviation from parent: Adds a blending step for short-lag origins that incorporates
the recent epidemic level (median of last 3 observations) with a 0.3 weight,
reducing over-reliance on the prior-year seasonal reference when current conditions
differ.
"""

import json
import math
import os

import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to observations available by target_end_date
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Step 1-2: Compute seasonal reference
        prior_year_target = target_end_date - pd.Timedelta(days=365)
        date_diffs = (df["date"] - prior_year_target).abs()
        mask = date_diffs <= pd.Timedelta(days=14)
        W = df[mask]

        if len(W) >= 1:
            seasonal_reference = float(W["admissions"].median())
        else:
            # Fallback: median of last min(12, n) observations
            k = min(12, n)
            seasonal_reference = float(df["admissions"].iloc[-k:].median())

        # Step 3: Determine if short-lag
        last_obs_date = df["date"].iloc[-1]
        gap_days = (target_end_date - last_obs_date).days

        # Step 4-5: Blend or use seasonal reference alone
        if gap_days <= 28:
            # Short-lag: blend with recent level
            k_recent = min(3, n)
            recent_median = float(df["admissions"].iloc[-k_recent:].median())
            prediction = 0.7 * seasonal_reference + 0.3 * recent_median
        else:
            # Long-lag: use seasonal reference alone
            prediction = seasonal_reference

    # Step 6: Final safety: ensure finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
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
