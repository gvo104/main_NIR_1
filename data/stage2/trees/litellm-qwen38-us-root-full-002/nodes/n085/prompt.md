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

sample_id: n085. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n041-d001", "hypothesis": "Averaging all weeks within ±14 days of the annual analogue date reduces the variance of the long-lag prediction compared to using a single closest point. The flu season's onset is smooth over a few weeks, so the window mean is a more stable estimate of the seasonal level. Expected to reduce MAE on the 7 long-lag origins where the current single-point lookup is sensitive to which exact week is selected.", "implementation_instructions": "In the w > 4 branch, replace the single-row lookup with: (1) compute analogue_date = target_end_date - pd.Timedelta(days=364); (2) create a mask of all rows where abs(df['date'] - analogue_date).days <= 14; (3) if any rows match, prediction = mean of their admissions values; (4) if no rows match (empty window), fall back to the current behavior: idx = (df['date'] - analogue_date).abs().idxmin(); prediction = float(df['admissions'].iloc[idx]). All other logic (short-lag branch, n==1, n==0 fallbacks) remains unchanged. Required inputs: history.csv and task.json only. Fallback: if the ±14-day window is empty, use the single closest row as before.", "rationale": "The long_lag case has target_end_date 2024-11-16, so the annual analogue date is 2023-11-18 (value 3422 from calendar_rows). Adjacent weeks 2023-11-11 and 2023-11-25 are also in the 83-row history (range 2022-10-01 to 2024-04-27) and represent the same seasonal phase. The current method picks only the single closest row, making the forecast sensitive to small date mismatches.", "title": "Multi-week seasonal average for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "Method computes analogue_date = 2024-11-16 - 364d = 2023-11-18, finds rows within ±14 days (including 2023-11-11, 2023-11-18, 2023-11-25 all present in history), and returns their mean instead of the single value 3422."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5151.080237365188. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Exponential (log-linear) trend blend for short-lag origins in weekly US influenza
hospital admissions.

Mechanism:
- Compute w = (target_end_date - last_obs_date).days / 7.0.
- If n >= 2 and w <= 4:
  (a) Exponential trend: Take the last min(6, n) observations. Filter to positive
      values. If >= 3 positive values remain, fit OLS log(y_i) = a + b*t_i where
      t_i = 0, 1, ..., m-1. Exponential prediction = exp(a + b*(m-1+w)).
      If fewer than 3 positive values, fall back to the damped linear trend
      (parent mechanism).
  (b) Seasonal ratio: find the row closest to (last_obs_date - 364 days) -> val_ref,
      and the row closest to (target_end_date - 364 days) -> val_target.
      If both exist and val_ref > 0: sr = (last_value / val_ref) * val_target.
      Otherwise: sr = trend_component (fallback).
  (c) prediction = 0.5 * trend_component + 0.5 * sr, clipped to >= 0.
- If n >= 2 and w > 4: use annual analogue (row closest to target_end_date - 364 days).
- If n == 1: use that single value.
- If n == 0: prediction = 0.0.

Rationale: During rapid seasonal onset, weekly influenza admissions follow
approximately exponential growth. A log-linear trend fitted to recent rising
observations captures the convex acceleration that the parent's damped linear
trend systematically under-predicts. This reduces under-prediction bias on
short-lag origins during the rising phase of the season.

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
        m = min(6, n)
        y = df["admissions"].iloc[-m:].values.astype(float)
        x = np.arange(m, dtype=float)
        last_value = float(y[-1])

        # (a) Exponential (log-linear) trend
        positive_mask = y > 0
        y_pos = y[positive_mask]
        x_pos = x[positive_mask]
        m_pos = len(y_pos)

        if m_pos >= 3:
            # Fit OLS: log(y_i) = a + b * t_i
            log_y = np.log(y_pos)
            x_mean = x_pos.mean()
            ly_mean = log_y.mean()
            ss_xx = np.sum((x_pos - x_mean) ** 2)
            ss_xy = np.sum((x_pos - x_mean) * (log_y - ly_mean))

            if ss_xx > 0:
                b = ss_xy / ss_xx
                a = ly_mean - b * x_mean
                # Prediction at time m_pos - 1 + w (extrapolate w weeks beyond last positive obs)
                # Note: we use the index of the last positive observation in the original x
                last_pos_idx = x_pos[-1]
                pred_time = last_pos_idx + w
                trend_component = np.exp(a + b * pred_time)
                trend_component = max(0.0, float(trend_component))
            else:
                # Degenerate case (shouldn't happen with m_pos >= 3 and distinct x)
                trend_component = max(0.0, last_value)
        else:
            # Fallback: parent's damped linear trend
            x_mean = x.mean()
            y_mean = y.mean()
            ss_xx = np.sum((x - x_mean) ** 2)
            ss_xy = np.sum((x - x_mean) * (y - y_mean))

            if ss_xx > 0:
                b = ss_xy / ss_xx
            else:
                b = 0.0

            phi = 0.5
            damped_sum = phi * (1.0 - phi**w) / (1.0 - phi)
            trend_component = last_value + b * damped_sum
            trend_component = max(0.0, trend_component)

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
            sr = trend_component  # fallback

        sr = max(0.0, sr)

        # (c) Blend
        prediction = 0.5 * trend_component + 0.5 * sr
        prediction = max(0.0, prediction)

    elif n >= 2 and w > 4:
        # Annual analogue fallback: find row closest to target_end_date - 364 days
        analogue_date = target_end_date - pd.Timedelta(days=364)
        idx = (df["date"] - analogue_date).abs().idxmin()
        prediction = float(df["admissions"].iloc[idx])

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
