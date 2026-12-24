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

sample_id: n057. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n027-d001", "hypothesis": "The parent's short-lag formula uses only the last two weeks and discards seasonal context. During flu season onset (values rising from near-zero), the 364-day analogue provides a stronger signal for the target level than the recent trend alone. Blending 60% damped trend with 40% seasonal analogue should reduce MAE on the 28 short-lag origins by capturing where the season was heading last year at this point.", "implementation_instructions": "Read task.json and history.csv. Compute lag_days. If lag_days <= 60: (1) damped = last + 0.5*max(0, last-prev) (or just last if only 1 row). (2) seasonal_anchor = target_end_date - 364 days; find nearest row within 14 days of seasonal_anchor. If found, seasonal = that row's value. If not found within 14 days, expand to 28 days. If still not found, seasonal = None. (3) If seasonal is not None and seasonal > 0: forecast = 0.6*damped + 0.4*seasonal. Otherwise forecast = damped. If lag_days > 60: use the parent's centered median logic unchanged (anchor = target_end_date - 364, median within 21 days, fallbacks as in parent). Fallback for empty history: 0.0. Clamp to nonnegative finite.", "rationale": "In the short_lag case, recent values are 7,0,5,7,15,55 (clear seasonal onset) and the 364-day analogue at 2023-11-25 is 178. The parent's damped trend gives 75, which may underpredict if the season follows last year's trajectory. The seasonal context is entirely discarded by the parent's short-lag branch.", "title": "Blended short-lag with seasonal context", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "lag_days=14<=60 so short-lag branch; damped=55+0.5*(55-15)=75; seasonal_anchor=2023-11-26, nearest row 2023-11-25=178; forecast=0.6*75+0.4*178=116.2"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 336.0571428571429. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Centered median seasonal analogue for long-lag; damped recent trend for short lag.

Mechanism:
- Short-lag (lag_days <= 60): prediction = last_val + 0.5 * max(0, last_val - prev_val).
  This captures seasonal onset (positive week-over-week change) while damping noise.
  If only one row exists, use that value. If no rows, prediction = 0.
- Long-lag (lag_days > 60): Compute anchor = target_end_date - 364 days.
  Find all rows with |date - anchor| <= 21 days.
  If 2 or more rows exist, forecast = median of their admissions values.
  If exactly 1 row exists, use that row's value.
  If 0 rows within 21 days, expand window to 28 days and use the closest row's value.
  If still none, fall back to median of admissions in target month of previous year,
  then median of all admissions, then 0.0.

Deviation from direction: None. The implementation follows the direction exactly.

Control check:
- issue_date: 2024-11-06, target_end_date: 2024-11-16, target_lag_days: 203
- Last row: 2024-04-27, so lag_days = (2024-11-16 - 2024-04-27).days = 203 > 60
- anchor = 2024-11-16 - 364 days = 2023-11-18
- Within ±21 days of anchor: only 2023-11-18 (123)
- Single observation → forecast = 123.0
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
            # SHORT-LAG: damped recent trend
            if len(df) >= 2:
                prev_val = float(values[-2])
                forecast = last_val + 0.5 * max(0.0, last_val - prev_val)
            else:
                forecast = last_val
        else:
            # LONG-LAG: centered median seasonal analogue
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diff = (dates - anchor).abs()

            forecast = None

            # Step 1: Find all rows within 21 days of anchor
            mask_21 = date_diff <= pd.Timedelta(days=21)
            n_21 = int(mask_21.sum())
            if n_21 >= 2:
                forecast = float(df.loc[mask_21, "admissions"].median())
            elif n_21 == 1:
                forecast = float(df.loc[mask_21, "admissions"].values[0])

            # Step 2: If no rows within 21 days, expand to 28 days
            if forecast is None:
                mask_28 = date_diff <= pd.Timedelta(days=28)
                if mask_28.any():
                    candidates = df[mask_28].copy()
                    candidates["diff"] = (candidates["date"] - anchor).abs()
                    closest_idx = candidates["diff"].idxmin()
                    forecast = float(df.loc[closest_idx, "admissions"])

            # Step 3: Fallback - median admissions in target month of previous year
            if forecast is None:
                target_month = target_end_date.month
                prev_year = target_end_date.year - 1
                mask_month = (df["date"].dt.month == target_month) & (
                    df["date"].dt.year == prev_year
                )
                if mask_month.any():
                    forecast = float(df.loc[mask_month, "admissions"].median())

            # Step 4: Fallback - median of all admissions
            if forecast is None:
                forecast = float(np.median(values))

            # Step 5: Fallback - 0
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
