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

sample_id: n082. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n040-d000", "hypothesis": "The intensity-scaled analogue over-predicts for long-lag origins because the ratio of post-peak (April) values does not linearly transfer to onset-week (November) values. The raw annual analogue (last year's value at the target week) is a more stable and less biased estimate for the 7 long-lag origins.", "implementation_instructions": "Modify the long-lag branch (n>=2 and w>4) in the parent code. Replace the intensity-scaled analogue with the raw annual analogue: (1) Compute analogue_date = target_end_date - 364 days. (2) Find the row in history.csv with date closest to analogue_date; call its admissions value val_target. (3) Set prediction = val_target. (4) Clip to >= 0. Fallback: if no row exists within 28 days of analogue_date, fall back to the damped trend (OLS on last min(6,n) observations, phi=0.5, damped_sum = phi*(1-phi^w)/(1-phi), prediction = last_value + b*damped_sum, clipped to >=0). Keep the short-lag branch unchanged.", "rationale": "In the long_lag case, the parent predicts 3422*(2337/909)≈8798, but the short_lag case shows 2024-11-09 had only 2516 admissions, making 8798 implausibly high. The raw analogue of 3422 is far more reasonable given the observed trajectory.", "title": "Raw annual analogue for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "prediction equals 3422 (the raw admissions value at 2023-11-18, the closest date to target_end_date minus 364 days)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5514.917423977906. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Seasonal intensity-scaled analogue for long-lag origins in weekly US influenza hospital admissions.

Mechanism:
- Compute w = (target_end_date - last_obs_date).days / 7.0.
- If n >= 2 and w <= 4:
  (a) Damped trend: OLS on last min(6, n) observations, phi=0.5,
      damped_sum = phi*(1-phi**w)/(1-phi), prediction_dt = last_value + b*damped_sum.
  (b) Seasonal ratio: find the row closest to (last_obs_date - 364 days) -> val_ref,
      and the row closest to (target_end_date - 364 days) -> val_target.
      If both exist and val_ref > 0: sr = (last_value / val_ref) * val_target.
      Otherwise: sr = damped_trend (fallback).
  (c) prediction = 0.5 * damped_trend + 0.5 * sr, clipped to >= 0.
- If n >= 2 and w > 4 (long-lag branch, MODIFIED):
  (a) Find the annual analogue row: closest date to target_end_date - 364 days -> val_target.
  (b) Find the reference row: closest date to last_obs_date - 364 days -> val_ref.
  (c) If val_ref > 0: scale = last_value / val_ref; prediction = val_target * scale.
  (d) If val_ref == 0 or not found: prediction = val_target (fallback to raw analogue).
  (e) Clip prediction to >= 0.
- If n == 1: use that single value.
- If n == 0: prediction = 0.0.

Rationale: During long-lag origins (e.g., late spring observations forecasting
autumn), the raw annual analogue ignores that the current season's intensity
may differ substantially from last year's. By scaling the prior-year target
value by the ratio of this year's last observed value to last year's value at
the same calendar point, we capture inter-season intensity differences.

Control check:
- target_end_date = 2024-11-16, last_obs_date = 2024-04-27
- w = 203/7 ≈ 29 → long-lag branch
- val_target = admissions at 2023-11-18 = 3422
- val_ref = admissions at 2023-04-29 = 909
- scale = 2337 / 909 ≈ 2.571
- prediction = 3422 * 2.571 ≈ 8798 (exceeds 3422 as expected)

Deviation from plan: None. Implementation follows the planner direction exactly.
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
    last_obs_date = df["date"].iloc[-1]

    # Compute gap in weeks between last observation and target
    w = (target_end_date - last_obs_date).days / 7.0

    if n >= 2 and w <= 4:
        # (a) Damped trend on last min(6, n) observations
        m = min(6, n)
        y = df["admissions"].iloc[-m:].values.astype(float)
        x = np.arange(m, dtype=float)

        x_mean = x.mean()
        y_mean = y.mean()
        ss_xx = np.sum((x - x_mean) ** 2)
        ss_xy = np.sum((x - x_mean) * (y - y_mean))

        # ss_xx > 0 guaranteed since m >= 2 and x are distinct
        b = ss_xy / ss_xx

        phi = 0.5
        damped_sum = phi * (1.0 - phi**w) / (1.0 - phi)

        last_value = float(y[-1])
        damped_trend = last_value + b * damped_sum
        damped_trend = max(0.0, damped_trend)

        # (b) Seasonal ratio
        ref_date = last_obs_date - pd.Timedelta(days=364)
        target_analogue_date = target_end_date - pd.Timedelta(days=364)

        ref_idx = (df["date"] - ref_date).abs().idxmin()
        target_analogue_idx = (df["date"] - target_analogue_date).abs().idxmin()

        val_ref = float(df["admissions"].iloc[ref_idx])
        val_target = float(df["admissions"].iloc[target_analogue_idx])

        if val_ref > 0:
            sr = (last_value / val_ref) * val_target
        else:
            sr = damped_trend  # fallback

        sr = max(0.0, sr)

        # (c) Blend
        prediction = 0.5 * damped_trend + 0.5 * sr
        prediction = max(0.0, prediction)

    elif n >= 2 and w > 4:
        # Long-lag branch: seasonal intensity-scaled analogue
        last_value = float(df["admissions"].iloc[-1])

        # (a) Annual analogue: closest date to target_end_date - 364 days
        analogue_date = target_end_date - pd.Timedelta(days=364)
        analogue_idx = (df["date"] - analogue_date).abs().idxmin()
        val_target = float(df["admissions"].iloc[analogue_idx])

        # (b) Reference row: closest date to last_obs_date - 364 days
        ref_date = last_obs_date - pd.Timedelta(days=364)
        ref_idx = (df["date"] - ref_date).abs().idxmin()
        val_ref = float(df["admissions"].iloc[ref_idx])

        # (c) Scale if val_ref > 0
        if val_ref > 0:
            scale = last_value / val_ref
            prediction = val_target * scale
        else:
            # (d) Fallback to raw annual analogue
            prediction = val_target

        # (e) Clip to nonnegative
        prediction = max(0.0, prediction)

    elif n == 1:
        # Naive fallback: single observation
        prediction = float(df["admissions"].iloc[0])

    else:
        # No data available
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
