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

sample_id: n069. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n033-d001", "hypothesis": "A single prior-year observation is a noisy estimate of the typical seasonal level at the target date. Pooling observations from all available prior years within ±14 days of the corresponding date reduces variance in the seasonal reference. Expected effect: more stable seasonal estimate, particularly beneficial for the 7 long-lag origins where the seasonal reference is the sole signal, and a modest improvement on short-lag origins where it carries 0.7 weight.", "implementation_instructions": "1. Read history.csv and task.json as in the parent. 2. For each year offset k = 1, 2, 3 (up to the range covered by the data), compute the reference date = target_end_date - 365*k days. Find all observations whose date falls within ±14 days of this reference date. 3. Collect all such observations across all k values. The seasonal reference is the median of all collected admissions values. 4. Fallback: if no observations are found for any k, use the median of the last min(12, n) observations (same as parent). 5. Determine short-lag: (target_end_date - last_obs_date).days <= 28. 6. If short-lag: forecast = 0.7 * seasonal_reference + 0.3 * median of last min(3, n) observations (same blend as parent, but with the improved multi-year seasonal reference). 7. If long-lag: forecast = seasonal_reference. 8. Clamp to finite nonnegative. Write to ./working/prediction.json.", "rationale": "The long_lag fixed input has 83 rows spanning 2022-10-01 through 2024-04-27, meaning observations near 2022-11-16 are available. The parent uses only the 2023-11-18 value (373) as the seasonal reference, discarding the 2022 November information that could confirm or correct the seasonal level.", "title": "Multi-year seasonal reference", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-20", "2024-04-27"], "expected": "Seasonal reference is the median of all observations within ±14d of 2023-11-16 AND ±14d of 2022-11-16. The 2023-11-18=373 is included; if a 2022 observation exists in [2022-11-02, 2022-11-30], the reference becomes median({373, that_value}) rather than the parent's single value 373, and the long-lag forecast equals this multi-year median."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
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
