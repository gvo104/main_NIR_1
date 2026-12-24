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

sample_id: n081. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n039-d001", "hypothesis": "During rapid flu onset the weekly admissions grow approximately exponentially, not linearly. A log-linear (exponential) fit to the recent window captures the compounding growth rate and, when damped with the same phi=0.5 factor applied to the exponent, yields a higher and more accurate 2-week-ahead prediction than the linear damped trend. Expected effect: reduces underprediction on short-lag origins where the recent series shows convex (accelerating) growth.", "implementation_instructions": "1. Read task.json and history.csv. Compute w as in parent. 2. If w <= 4 and n >= 2: (a) Take the last m = min(6, n) observations. (b) Check if all values are > 0. If yes, fit log-linear model: ln(y) = A + B*x via OLS on x = arange(m). Compute B (log-growth rate). (c) Compute damped_sum = phi*(1-phi**w)/(1-phi) with phi=0.5 (same as parent, = 0.75 for w=2). (d) Exponential damped prediction: exp_pred = last_value * exp(B * damped_sum). (e) Also compute the linear damped prediction (lin_pred) as in parent. (f) Selection: if B > 0 and the last 3 observations show increasing week-over-week ratios (y[-1]/y[-2] > y[-2]/y[-3] > 1), use exp_pred. Otherwise use lin_pred. (g) Clip to >= 0. 3. Fallback: if any of the last m values is 0 or non-positive, skip the exponential branch and use the linear damped trend. If B is non-finite, use lin_pred. 4. For w > 4, retain the parent's distance-weighted annual analogue unchanged. 5. Write prediction to ./working/prediction.json.", "rationale": "In the short_lag fixed input, the last three values (1070, 1440, 2516) show week-over-week ratios of ~1.35 and ~1.75, indicating accelerating growth. A linear OLS slope of ~434/week underestimates the next two weeks, while an exponential fit (log-linear slope ~0.48/week) with damping gives 2516*exp(0.48*0.75)≈3595, better reflecting the compounding trajectory.", "title": "Exponential damped trend for accelerating short-lag onset", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "The acceleration condition is met (2516/1440≈1.75 > 1440/1070≈1.35 > 1), so the exponential branch is selected and the prediction (~3595) exceeds the linear damped trend (~2842), reflecting the compounding growth in the recent series."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5447.63693877551. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Long-lag distance-weighted annual analogue for weekly US influenza hospital admissions.

Mechanism:
- Compute w = (target_end_date - last_obs_date).days / 7.0.
- If n >= 2 and w <= 4: fit OLS on last min(6, n) observations to get slope b.
  Compute damped_sum = phi * (1 - phi**w) / (1 - phi) with phi = 0.5.
  prediction = last_value + b * damped_sum, clipped to >= 0.
- If n >= 2 and w > 4: compute analogue_date = target_end_date - 364 days.
  Find the index of the row closest to analogue_date in the sorted history.
  Take that row plus up to one adjacent row before and one after (yielding 1-3 rows).
  For each candidate row, compute weight = 1/(1 + abs(date - analogue_date).days / 7.0).
  prediction = sum(weight * admissions) / sum(weights), clipped to >= 0.
  If sum_weights is 0 or not finite, fall back to admissions at the closest row.
- If n == 1: use that single value.
- If n == 0: prediction = 0.0.

Deviation from parent: The parent's long-lag branch takes the unweighted mean of up to
3 adjacent weekly observations around the analogue date. This implementation uses
inverse-distance weighting so that the row closest to the exact prior-year target date
dominates the prediction, while adjacent weeks still contribute smoothing. This is
expected to improve long-lag origins where the prior-year target falls exactly on an
observed date, without affecting short-lag origins (w <= 4).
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
        # Damped trend on last min(6, n) observations
        m = min(6, n)
        y = df["admissions"].iloc[-m:].values.astype(float)
        x = np.arange(m, dtype=float)

        # OLS: y = a + b*x
        x_mean = x.mean()
        y_mean = y.mean()
        ss_xx = np.sum((x - x_mean) ** 2)
        ss_xy = np.sum((x - x_mean) * (y - y_mean))

        # ss_xx > 0 guaranteed since m >= 2 and x are distinct
        b = ss_xy / ss_xx

        # Damped sum: sum of phi^i for i=1..w (continuous approximation)
        phi = 0.5
        damped_sum = phi * (1.0 - phi**w) / (1.0 - phi)

        last_value = float(y[-1])
        prediction = last_value + b * damped_sum
        prediction = max(0.0, prediction)

    elif n >= 2 and w > 4:
        # Distance-weighted annual analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)
        idx = (df["date"] - analogue_date).abs().idxmin()

        # Take the row at idx plus one before and one after (if they exist)
        lo = max(0, idx - 1)
        hi = min(n - 1, idx + 1)

        candidate_dates = df["date"].iloc[lo : hi + 1]
        candidate_admissions = df["admissions"].iloc[lo : hi + 1].values.astype(float)

        # Compute inverse-distance weights
        dists = (candidate_dates - analogue_date).abs().dt.days
        weights = 1.0 / (1.0 + dists / 7.0)

        sum_weights = float(np.sum(weights))
        if sum_weights > 0 and np.isfinite(sum_weights):
            prediction = float(np.sum(weights * candidate_admissions) / sum_weights)
        else:
            prediction = float(candidate_admissions[idx - lo])

        prediction = max(0.0, prediction)

    elif n == 1:
        # Naive fallback: single observation
        prediction = float(df["admissions"].iloc[0])

    else:
        # No data available
        prediction = 0.0

    # Ensure finite
    if not np.isfinite(prediction):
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
