# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n089. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n043-d001", "hypothesis": "During rapid season onset (week-over-week growth > 2x), the YoY intensity ratio is still increasing, so the current ratio underestimates the ratio at the target week two weeks ahead. A conservative multiplicative correction (growth^0.2, capped at 1.3) captures this upward drift without overcorrecting.", "implementation_instructions": "Read task.json and history.csv. Compute weeks_ahead and S_target as before. If weeks_ahead > 4: prediction = S_target. Else (short-lag): base = S_target * (last / denom) where denom = admissions closest to (last_date - 364d); fallback to S_target if denom=0. Compute growth = last / second_last if second_last > 0; else growth = last / mean(prior 3) if that mean > 0; else growth = 1. If growth > 2: correction = min(growth**0.2, 1.3); prediction = base * correction. Else: prediction = base. Clamp to max(0, prediction). Write to ./working/prediction.json.", "rationale": "In the short_lag case, admissions jumped from 15 to 55 (3.67x growth in one week), indicating the season is accelerating. A static YoY ratio assumes the intensity ratio is constant, but during onset the ratio is still rising, so the target-week ratio should be higher than the current-week ratio.", "title": "Growth-corrected YoY ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"], "expected": "growth=55/15=3.67>2, correction=min(3.67^0.2,1.3)=1.297, base=111.25, prediction≈144.3"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 369.0909802851994. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Smoothed 2-week YoY ratio for short-lag origins — weekly NY flu admissions forecasting.

Mechanism:
- For short-lag origins (weeks_ahead <= 4): Use a smoothed 2-week YoY ratio.
  - S_target = admissions of row closest to (target_end_date - 364 days)
  - Numerator = mean of the last 2 admissions (or last 1 if n < 2)
  - Denominator = mean of admissions from the two rows closest to
    (last_date - 364d) and (second_last_date - 364d)
  - prediction = S_target * (numerator / denominator)
  - Fallback: if either mean is 0 or undefined, use pure seasonal naive (S_target).

- For long-lag origins (weeks_ahead > 4): Use pure seasonal naive (S_target).

Rationale: Single-week YoY ratios are noisy near season onset when weekly
counts are low and volatile. Averaging over 2 weeks in both numerator and
denominator stabilizes the ratio estimate, reducing variance and MAE on
short-lag origins where the ratio is most influential.

Deviation from parent: The parent used only the last observation for the
numerator and a single denominator row. This version uses 2-week means in
both numerator and denominator for improved robustness. For long-lag origins,
the parent used a damped (sqrt) ratio; this direction specifies pure seasonal
naive instead, as the 2-week smoothing is the key innovation for short-lag.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        weeks_ahead = (target_end_date - last_date).days / 7.0

        # S_target: admissions of row closest to target_end_date - 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs_target = (df["date"] - target_last_year).abs()
        idx_target = diffs_target.idxmin()
        S_target = float(df["admissions"].iloc[idx_target])

        if weeks_ahead > 4:
            # Long-lag: pure seasonal naive
            prediction = S_target
        else:
            # Short-lag: smoothed 2-week YoY ratio
            # Numerator: mean of last 2 admissions (or last 1 if n < 2)
            if n >= 2:
                numerator = float(df["admissions"].iloc[-2:].mean())
            else:
                numerator = float(df["admissions"].iloc[-1])

            # Denominator: mean of rows closest to (last_date - 364d) and (second_last_date - 364d)
            last_date_ly = last_date - pd.Timedelta(days=364)
            diffs_1 = (df["date"] - last_date_ly).abs()
            idx_1 = diffs_1.idxmin()
            val_1 = float(df["admissions"].iloc[idx_1])

            if n >= 2:
                second_last_date = df["date"].iloc[-2]
                second_last_date_ly = second_last_date - pd.Timedelta(days=364)
                diffs_2 = (df["date"] - second_last_date_ly).abs()
                idx_2 = diffs_2.idxmin()
                val_2 = float(df["admissions"].iloc[idx_2])
                denominator = (val_1 + val_2) / 2.0
            else:
                denominator = val_1

            if numerator > 0 and denominator > 0:
                prediction = S_target * (numerator / denominator)
            else:
                # Fallback: pure seasonal naive
                prediction = S_target

    # Clamp to nonnegative
    prediction = max(0.0, float(prediction))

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
