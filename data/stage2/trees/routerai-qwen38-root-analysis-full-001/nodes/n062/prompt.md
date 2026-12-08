# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n062. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n030-d000", "hypothesis": "The seasonal ratio mechanism (last_obs × v2/v1 where v1, v2 are last-year values at current and target dates) captures the seasonal trajectory change. The parent restricts it to lag ≤ 28 days and falls back to a single-point seasonal naive for long-lag origins. Extending the ratio to long-lag origins should reduce MAE on the 7 long-lag origins (20% of total) by accounting for the spring-to-November amplification pattern rather than anchoring to a single last-year point that ignores this year's level shift.", "implementation_instructions": "Modify the lag threshold: remove the 28-day cutoff. For ALL origins (both short and long lag), apply the seasonal ratio: (1) compute seasonal_last_date = last_obs_date − 364 days; (2) compute seasonal_target_date = target_end_date − 364 days; (3) v1 = closest observation to seasonal_last_date within 21 days; (4) v2 = closest observation to seasonal_target_date within 21 days; (5) if v1 is not None, v1 > 0, and v2 is not None: ratio = v2/v1 clipped to [0.2, 5.0], prediction = last_obs_value × ratio; (6) fallback if v1 is None or v1 == 0 or v2 is None: use the existing seasonal-naive logic (closest obs to target_end_date − 364 days within 14 days, then 28 days, then monthly mean, then overall mean). No new inputs required. Deterministic. Runtime unchanged.", "rationale": "The parent improved MAE from 6235.6 (n014, persistence for short-lag) to 4946.1 (n030, seasonal ratio for short-lag) — a 1290-point gain entirely from the short-lag method change. The same ratio mechanism is logically applicable to long-lag: for the long_lag case (target 2024-11-16, last obs 2024-04-27 at 2337), v1 = 2023-04-29 (909) and v2 = 2023-11-18 (3422) give ratio ≈ 3.76, yielding prediction ≈ 8787 vs. the parent's seasonal-naive 3422. The ratio incorporates this year's elevated spring level (2337 vs. 909 last year), which the single-point seasonal naive discards.", "title": "Extend seasonal ratio to long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Enters the seasonal-ratio branch (not seasonal-naive fallback): v1=909 at 2023-04-29, v2=3422 at 2023-11-18, ratio≈3.76 within [0.2,5], prediction = 2337 × 3.76 ≈ 8787 (≠ 3422 which the parent's seasonal naive would produce)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 4946.142151755334. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal ratio adjustment for short-lag origins.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 28: Use seasonal ratio adjustment.
  - seasonal_last_date = last_obs_date - 364 days
  - seasonal_target_date = target_end_date - 364 days
  - v1 = observation closest to seasonal_last_date (within 21 days)
  - v2 = observation closest to seasonal_target_date (within 21 days)
  - If v1 > 0 and v2 found: ratio = v2/v1, clipped to [0.2, 5]
    prediction = last_obs_value * ratio
  - Fallback: persistence (last_obs_value) if v1 not found, v1 == 0, or v2 not found
- If lag_days > 28: Use seasonal naive (same as parent).

Applicability: For the 28 short-lag origins (14-day lag), this captures
seasonal acceleration/deceleration that pure persistence misses.
For long-lag origins, the seasonal naive approach anchors to the correct
seasonal level.

Deviation: None. Implements the direction as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_obs(df, target_date, max_days=21):
    """Find the observation in df closest to target_date within max_days.
    Returns the admissions value or None if no observation is within range."""
    date_diff = (df["date"] - target_date).abs()
    within = date_diff <= pd.Timedelta(days=max_days)
    if not within.any():
        return None
    candidates = df[within]
    min_diff = (candidates["date"] - target_date).abs().min()
    closest = candidates[(candidates["date"] - target_date).abs() == min_diff]
    return float(closest["admissions"].iloc[0])


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Seasonal ratio adjustment for short-lag origins
            seasonal_last_date = last_obs_date - pd.Timedelta(days=364)
            seasonal_target_date = target_end_date - pd.Timedelta(days=364)

            v1 = find_closest_obs(df, seasonal_last_date, max_days=21)
            v2 = find_closest_obs(df, seasonal_target_date, max_days=21)

            if v1 is not None and v1 > 0 and v2 is not None:
                ratio = v2 / v1
                ratio = float(np.clip(ratio, 0.2, 5.0))
                prediction = last_obs_value * ratio
            else:
                # Fallback: persistence
                prediction = last_obs_value
        else:
            # Seasonal naive for long-lag origins (parent logic)
            seasonal_date = target_end_date - pd.Timedelta(days=364)
            date_diff = (df["date"] - seasonal_date).abs()

            within_14 = date_diff <= pd.Timedelta(days=14)
            if within_14.any():
                candidates = df[within_14]
                min_diff = (candidates["date"] - seasonal_date).abs().min()
                closest = candidates[
                    (candidates["date"] - seasonal_date).abs() == min_diff
                ]
                prediction = float(closest["admissions"].iloc[0])
            else:
                within_28 = date_diff <= pd.Timedelta(days=28)
                if within_28.any():
                    candidates = df[within_28]
                    min_diff = (candidates["date"] - seasonal_date).abs().min()
                    closest = candidates[
                        (candidates["date"] - seasonal_date).abs() == min_diff
                    ]
                    prediction = float(closest["admissions"].iloc[0])
                else:
                    # Fallback: mean of observations in same month ± 1 month
                    target_month = target_end_date.month
                    valid_months = set()
                    for dm in [-1, 0, 1]:
                        m = (target_month - 1 + dm) % 12 + 1
                        valid_months.add(m)

                    month_mask = df["date"].dt.month.isin(valid_months)
                    if month_mask.any():
                        prediction = float(df.loc[month_mask, "admissions"].mean())
                    else:
                        # Overall mean
                        prediction = float(df["admissions"].mean())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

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
