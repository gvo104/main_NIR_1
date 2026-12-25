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

sample_id: n016. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n007-d000", "hypothesis": "For targets within 28 days of the last released week, the parent's OLS trend uses only the last 8 weeks and can over-extrapolate a steep flu upturn. Anchoring the forecast to the same calendar week last year, scaled by the latest observation relative to that same prior-year week, should reduce MAE on short-lag origins by using calendar information the parent discards. Expected benefit is largest when the recent slope is steep or noisy and the prior-year target/comparable weeks exist in history.", "implementation_instructions": "Implement a standalone variant that replaces only the gap<=28 branch; keep the parent long-lag branch unchanged. Read ./input/task.json and ./input/history.csv, sort by date. If no rows, write 0.0; if fewer than 3 rows, write the last admission. Let last_date and last_value be the final row, and gap=(target_end_date-last_date).days. If gap<=28: set target_analogue_date=target_end_date-364d and comparable_date=last_date-364d. Choose A as the admission at the history date closest to target_analogue_date, and B as the admission at the date closest to comparable_date. If the closest A or B date is more than 84 days from its anchor, fallback to last_value. Otherwise, if B is positive and finite, compute ratio=last_value/B, clip ratio to [0.5, 2.0], and set prediction=A*ratio if A is positive and finite, else last_value. If B is zero or not positive, prediction=A if A is positive and finite, else last_value. If gap>28, execute the parent's current long-lag seasonal ratio logic exactly. Clamp to finite nonnegative and write the prediction object to ./working/prediction.json. This uses only released history and target dates; no future data are used.", "rationale": "In the supplied short_lag case, target_end 2024-11-23 has prior-year target 2023-11-25 with 4387 admissions and prior-year last-observation week 2023-11-11 with 2776; the latest released observation 2024-11-09 is 2516. The parent short-lag branch does not use these calendar values. A seasonal anchor yields 4387*2516/2776, about 3976.11, a finite phase-consistent estimate, while the ancestor path shows a simpler persistence MAE of 6332.71 was lower than the linear branch's 7089.66, supporting a less trend-extrapolating short-lag mechanism.", "title": "Short-lag seasonal-anchor forecast", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "gap=14 days so the short-lag seasonal-anchor branch is used; A=4387 from 2023-11-25, B=2776 from 2023-11-11, ratio=2516/2776=0.906 inside the clip, prediction=4387*2516/2776 about 3976.11."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 7696.007819761567. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Seasonal Ratio Scaling for Long-Lag weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target within 28 days of last observation): Fit OLS linear
  trend on the last min(8, len) observations, extrapolate to target date.
- Long-lag regime (target > 28 days from last observation): Seasonal ratio scaling:
  (1) Find annual analogue: observation closest to target_end_date - 364 days -> A
  (2) Find comparable prior-year point: observation closest to (last_obs_date - 364 days) -> B
  (3) If B > 0: prediction = A * (last_obs_value / B)
  (4) If B == 0: prediction = A (fallback to raw annual analogue)
  (5) Clamp to max(0, prediction)

The ratio scaling captures the relative intensity of the current flu season
compared to the prior year at the same calendar phase, improving predictions
on long-lag origins where the season intensity may differ significantly from
the prior year.

Applicability: Best when the current season's trajectory (as captured by the
last observation relative to the same week last year) is indicative of the
season's overall intensity relative to the prior year.

Deviation: None from the selected planner direction. The short-lag branch is
preserved unchanged from the parent implementation.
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

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    elif n < 3:
        prediction = float(history["admissions"].iloc[-1])
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs_value = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 28:
            # Long-lag: Seasonal ratio scaling
            # Step 1: Annual analogue - observation closest to target_end_date - 364 days
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs_a = (history["date"] - target_last_year).abs()
            idx_a = diffs_a.idxmin()
            A = float(history["admissions"].iloc[idx_a])

            # Step 2: Comparable prior-year point - observation closest to last_obs_date - 364 days
            last_obs_last_year = last_obs_date - pd.Timedelta(days=364)
            diffs_b = (history["date"] - last_obs_last_year).abs()
            idx_b = diffs_b.idxmin()
            B = float(history["admissions"].iloc[idx_b])

            # Step 3 & 4: Apply ratio scaling or fallback
            if B > 0:
                ratio = last_obs_value / B
                prediction = A * ratio
            else:
                prediction = A

            # Step 5: Clamp to non-negative
            prediction = max(0.0, prediction)
        else:
            # Short-lag: Linear trend extrapolation on last N observations
            N = min(8, n)
            window = history.iloc[-N:].reset_index(drop=True)

            t = np.arange(N, dtype=float)
            y = window["admissions"].values.astype(float)

            first_of_window = window["date"].iloc[0]
            t_target = (target_end_date - first_of_window).days / 7.0

            # OLS: y = a + b*t
            t_mean = t.mean()
            y_mean = y.mean()

            S_tt = np.sum((t - t_mean) ** 2)
            S_ty = np.sum((t - t_mean) * (y - y_mean))

            if S_tt == 0:
                # Degenerate case (all t identical, impossible with N>=2)
                prediction = max(0.0, y_mean)
            else:
                b = S_ty / S_tt
                a = y_mean - b * t_mean
                prediction = max(0.0, a + b * t_target)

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
