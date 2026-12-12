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

sample_id: n025. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n011-d001", "hypothesis": "When gap > 28 days, the prior-year same-week value may be biased if the current season intensity differs from last year. Scaling the prior-year value by a damped ratio (current_recent_median / prior_year_same_season_median)^0.3 should reduce MAE on long-lag origins where the two seasons differ substantially in intensity.", "implementation_instructions": "Read task.json and history.csv as in parent. Compute gap_days. If gap_days <= 28: use persistence (last observation) as in parent. If gap_days > 28: (1) Compute seasonal baseline as in parent: cand = target_end - 364d, median of rows within ±14d of cand (fallback ±28d, then overall median). (2) Compute recent_median = median of last min(8, len(df)) admissions. (3) Compute prior_season_date = last_obs_date - 364d. Find prior_season_median = median of rows within ±21d of prior_season_date. If no rows found, prior_season_median = 0. (4) If prior_season_median > 0: ratio = recent_median / prior_season_median; ratio = min(max(ratio, 0.5), 3.0); scale = ratio ** 0.3; prediction = seasonal_baseline * scale. Else: prediction = seasonal_baseline. Clamp to max(0, prediction). Ensure finite before writing.", "rationale": "The long_lag fixed input shows recent spring-2024 values around 150-181 while the prior-year same-season point (2023-04-29) is only 26, indicating the current season is running far stronger. The prior-year winter value (2023-11-18 = 360) likely underestimates the 2024-25 winter peak. The parent uses the raw prior-year median without any adjustment for the intensity shift.", "title": "Damped seasonal ratio scaling for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"], "expected": "recent_median ≈ 164.5, prior_season_median = 26 (from 2023-04-29), ratio ≈ 6.3 clamped to 3.0, scale = 3.0^0.3 ≈ 1.39. Seasonal baseline ≈ 360. Prediction ≈ 360 * 1.39 ≈ 500, which exceeds the unadjusted parent value of ~360."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 515.6285714285714. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal median aggregation for long-lag origins in weekly CA influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_observation_date).days
- If gap_days <= 28: use persistence (last observation's admissions value)
- If gap_days > 28: compute cand = target_end_date - 364 days.
  Find all history rows with |date - cand| <= 14 days.
  - If count >= 2: prediction = median of those admissions
  - If count == 1: prediction = that single value
  - If count == 0: fall back to parent's chain (median within 28 days of cand, then overall median, then 0)

Applicability: For short-lag origins (gap <= 28 days), persistence is the strongest signal.
For long-lag origins (gap > 28 days), the prior-year same-week window provides a seasonally
relevant baseline. Using the median of all observations within ±14 days of the prior-year
candidate date is more robust than a single nearest observation, as it averages out
single-week anomalies and reduces forecast variance across origins.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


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
            # Persistence: use last observation
            prediction = last_obs_val
        else:
            # Prior-year analogue with median aggregation over ±14 day window
            cand = target_end_date - pd.Timedelta(days=364)

            # Find all rows within ±14 days of cand
            diff = (df["date"] - cand).abs()
            mask_14 = diff <= pd.Timedelta(days=14)
            candidates = df[mask_14]

            if len(candidates) >= 2:
                prediction = float(candidates["admissions"].median())
            elif len(candidates) == 1:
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
