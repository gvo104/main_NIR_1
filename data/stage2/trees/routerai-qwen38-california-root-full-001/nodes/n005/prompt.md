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

sample_id: n005. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n001-d001", "hypothesis": "For the 7 long-lag origins, the parent uses a single prior-year week which is a noisy point estimate of the seasonal level. Averaging all prior-year observations within ±14 days of the target-minus-364 date reduces variance and gives a more stable seasonal anchor. Expected effect: lower MAE on the 7 long-lag origins by smoothing out single-week anomalies in the prior-year data.", "implementation_instructions": "1. Read ./input/task.json and ./input/history.csv (parse dates, sort ascending). 2. Compute gap_days = (target_end_date - last_observation_date).days. 3. If gap_days <= 28: prediction = float(last_observation_admissions) (persistence, same as direction 1). 4. If gap_days > 28: compute cand = target_end_date - 364 days. Define window as all observations where |obs_date - cand| <= 14 days. If window has ≥ 1 observation: prediction = float(mean of admissions in window). 5. Fallback: if no obs within 14 days, widen to 28 days and take mean; if still none, use overall median; if history empty, prediction = 0. 6. Clamp: if not finite or < 0, set to 0. 7. Write {\"prediction\": prediction} to ./working/prediction.json.", "rationale": "The parent's prior-year logic picks exactly one observation (nearest to target−364 within 7 days). A single week's influenza admissions can be an outlier relative to the surrounding seasonal peak. The 7 long-lag origins rely entirely on this seasonal signal since recent data is 5+ months stale, so reducing its variance directly improves their contribution to overall MAE.", "title": "Multi-week prior-year window for long-lag seasonal estimate", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2024-04-20"], "expected": "Gap from last obs (2024-04-27) to target (2024-11-16) is 203 days > 28, so the seasonal branch activates. cand = 2023-11-17; the 14-day window [2023-11-03, 2023-12-01] captures 2023-11-18 (admissions=360). Prediction is the mean of all window observations, which includes 360 and any other rows in that range from the 83-row history."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 896.8571428571429. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Same-week prior-year analogue forecast for weekly CA influenza hospital admissions.

Mechanism: Compute candidate date = target_end_date - 364 days. Find the
observation nearest to that candidate date (within 7 days). If found, output
its admissions value (ties broken toward the later date). Fallback: median
of observations within 28 days of candidate, else overall median, else 0.

Applicability: Works for both short-lag and long-lag regimes. For long-lag
origins where recent data are stale (e.g., spring data when target is winter),
the prior-year same-week analogue provides a seasonally relevant baseline.
For short-lag origins, the prior-year week still serves as a reasonable
seasonal reference.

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

    # Compute candidate date: exactly 364 days before target_end_date
    cand = target_end_date - pd.Timedelta(days=364)

    # Primary: find observation nearest to cand within 7 days
    diff = (df["date"] - cand).abs()
    mask_7 = diff <= pd.Timedelta(days=7)

    if mask_7.any():
        candidates = df[mask_7].copy()
        candidates["dist"] = (candidates["date"] - cand).abs()
        # Sort by distance ascending, then by date descending (ties -> later)
        candidates = candidates.sort_values(["dist", "date"], ascending=[True, False])
        prediction = float(candidates.iloc[0]["admissions"])
    else:
        # Fallback 1: median of rows within 28 days of cand
        mask_28 = (df["date"] - cand).abs() <= pd.Timedelta(days=28)
        if mask_28.any():
            prediction = float(df.loc[mask_28, "admissions"].median())
        else:
            # Fallback 2: overall median
            if len(df) > 0:
                prediction = float(df["admissions"].median())
            else:
                prediction = 0.0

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
