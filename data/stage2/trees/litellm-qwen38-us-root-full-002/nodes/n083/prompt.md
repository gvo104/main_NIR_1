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

sample_id: n083. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n040-d001", "hypothesis": "During rapid seasonal onset (values rising sharply over the recent weeks), the seasonal ratio—which encodes last year's expected acceleration from the reference week to the target week—is more informative than the damped trend, which extrapolates a short linear window. Shifting the blend from 0.5/0.5 to 0.3/0.7 (trend/seasonal) should reduce MAE on the 28 short-lag origins.", "implementation_instructions": "In the short-lag branch (n>=2 and w<=4), change the blend weights from 0.5*damped_trend + 0.5*sr to 0.3*damped_trend + 0.7*sr. All other components remain identical: damped trend uses OLS on last min(6,n) observations with phi=0.5; seasonal ratio uses closest-date matching to (last_obs_date-364d) and (target_end_date-364d) with fallback to damped_trend if val_ref==0. Clip final prediction to >=0. Keep the long-lag branch as-is (this direction is independent of Direction 1).", "rationale": "In the short_lag case, the damped trend gives ~2842 while the seasonal ratio gives ~3976. The recent trajectory (287→2516 over 6 weeks) shows convex acceleration that a linear damped trend underestimates for a 2-week-ahead forecast, while the seasonal ratio captures last year's actual shape over the same interval.", "title": "Increase seasonal ratio weight to 0.7 in short-lag blend", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "prediction is between 3500 and 3800 (computed as 0.3*2842 + 0.7*3976 ≈ 3636), reflecting heavier weight on the seasonal ratio component"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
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
