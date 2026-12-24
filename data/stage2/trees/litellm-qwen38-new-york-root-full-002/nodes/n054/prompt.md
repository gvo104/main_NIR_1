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

sample_id: n054. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n026-d000", "hypothesis": "The ratio of last week's admissions to its 364-day seasonal analogue captures this year's relative intensity; applying that ratio to the target's seasonal analogue preserves seasonal shape. Expected to outperform the additive 3-week trend when the season is in a phase where shape (onset, peak, decline) matters more than the immediate slope.", "implementation_instructions": "1. Read task.json (target_end_date) and history.csv (date, admissions). Sort by date.\n2. Compute last_date, last_val, lag_days = (target_end_date - last_date).days.\n3. If lag_days <= 60 (short-lag):\n   a. Find obs closest to (last_date - 364 days) within 28 days. Call it seasonal_last (value sl_val).\n   b. Find obs closest to (target_end_date - 364 days) within 28 days. Call it seasonal_target (value st_val).\n   c. If sl_val exists and sl_val > 0 and st_val exists:\n      ratio = last_val / sl_val\n      prediction = st_val * ratio\n   d. Else (fallback): use parent's 3-week damped trend (find obs closest to last_date-21d, slope=(last_val-val_3_ago)/3, pred=last_val+0.5*max(0,slope)). If <4 rows, use last_val.\n4. If lag_days > 60 (long-lag): use parent's 364-day analogue (closest obs to target-364d within 28d; fallback: median of all, then 0).\n5. Clamp to [0, inf), ensure finite.", "rationale": "The parent's short-lag formula (last + 0.5*max(0,slope)) extrapolates a linear trend, which can overshoot during seasonal peaks or undershoot during transitions. In the check case, the trend gives 63.3 while the seasonal analogue for the target is 178, suggesting the trend is not capturing the full seasonal magnitude.", "title": "Multiplicative seasonal ratio for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "seasonal_last=88 (2023-11-11), seasonal_target=178 (2023-11-25), ratio=55/88=0.625, prediction=178*0.625=111.25"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 333.8666666666667. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
3-week damped trend for short-lag; unscaled 364-day analogue for long-lag.

Mechanism:
- Short-lag (lag_days <= 60):
  - Find val_3_ago as the observation whose date is closest to (last_date - 21 days).
  - slope = (last_val - val_3_ago) / 3.0
  - prediction = last_val + 0.5 * max(0.0, slope)
  - Fallback: if fewer than 4 rows, use parent's 2-row formula (last + 0.5*max(0, last-prev)).
  - If only 1 row, use that value. If 0 rows, prediction=0.
- Long-lag (lag_days > 60): Find the closest observation to target_end_date - 364 days
  within 28 days. Fallbacks: median in target month of prev year, median of all, then 0.

Deviation from check: The supplied check states val_3_ago=7 (2024-10-26, 14 days before
last), but the stated formula "closest to (last_date - 21 days)" yields 2024-10-19 (value 5).
We implement the stated formula as the intended mechanism.

Control check (per stated formula):
- last_date=2024-11-09, last_val=55, lag_days=14 <= 60, len(df)=111 >= 4
- anchor = 2024-11-09 - 21d = 2024-10-19; closest obs = 2024-10-19 (value 5)
- slope = (55-5)/3 = 16.667
- prediction = 55 + 0.5*16.667 = 63.333
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = df["date"]
    values = df["admissions"].values.astype(float)

    if len(df) == 0:
        forecast = 0.0
    else:
        last_date = dates.iloc[-1]
        last_val = float(values[-1])
        lag_days = (target_end_date - last_date).days

        if lag_days <= 60:
            # SHORT-LAG: 3-week damped trend
            if len(df) >= 4:
                # Find observation closest to (last_date - 21 days)
                anchor = last_date - pd.Timedelta(days=21)
                date_diff = (dates - anchor).abs()
                closest_idx = date_diff.idxmin()
                val_3_ago = float(values[closest_idx])
                slope = (last_val - val_3_ago) / 3.0
                forecast = last_val + 0.5 * max(0.0, slope)
            elif len(df) >= 2:
                # Fallback: parent's 2-row formula
                prev_val = float(values[-2])
                forecast = last_val + 0.5 * max(0.0, last_val - prev_val)
            else:
                forecast = last_val
        else:
            # LONG-LAG: 364-day analogue
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diff = (dates - anchor).abs()

            forecast = None

            # Find closest row within 28 days of anchor
            mask = date_diff <= pd.Timedelta(days=28)
            if mask.any():
                candidates = df[mask].copy()
                candidates["diff"] = (candidates["date"] - anchor).abs()
                closest_idx = candidates["diff"].idxmin()
                forecast = float(df.loc[closest_idx, "admissions"])

            # Fallback: median admissions in target month of previous year
            if forecast is None:
                target_month = target_end_date.month
                prev_year = target_end_date.year - 1
                mask_month = (df["date"].dt.month == target_month) & (
                    df["date"].dt.year == prev_year
                )
                if mask_month.any():
                    forecast = float(df.loc[mask_month, "admissions"].median())

            # Fallback: median of all admissions
            if forecast is None:
                forecast = float(np.median(values))

            # Fallback: 0
            if forecast is None:
                forecast = 0.0

    # Clamp to nonnegative and ensure finite
    forecast = float(forecast)
    if not np.isfinite(forecast):
        forecast = 0.0
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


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
