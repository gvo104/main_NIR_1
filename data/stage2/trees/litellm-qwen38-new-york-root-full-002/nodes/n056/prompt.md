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

sample_id: n056. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n027-d000", "hypothesis": "The centered median slightly increased MAE vs the single-point analogue (336.06 vs 335.43), suggesting the median dilutes the signal. Scaling the single 364-day anchor by the ratio of the last observation to its own 364-day analogue captures relative seasonal intensity. When this year's season is stronger than last year's at the same calendar point, the November target should be proportionally higher. Expected to reduce long-lag error by 10-30% on the 7 long-lag origins.", "implementation_instructions": "Read task.json for target_end_date and history.csv. Compute lag_days = (target_end_date - last_date).days. If lag_days <= 60, use the parent's short-lag formula (last + 0.5*max(0, last-prev)). If lag_days > 60: (1) anchor = target_end_date - 364 days; find the single nearest row to anchor within 28 days (use its value as base). (2) Compute scale: find the 364-day analogue of the last observation (last_date - 364 days, nearest row within 28 days). If found and its value > 0, ratio = last_val / analogue_val, clipped to [0.5, 2.0]. Otherwise ratio = 1.0. (3) forecast = base * ratio. Fallbacks: if no row within 28 days of anchor, expand to 42 days; if still none, use median of all admissions in the target month of the previous year; if none, median of all admissions; if empty, 0.0. Clamp to nonnegative finite.", "rationale": "n012 (single-point 364-day analogue, MAE 335.43) outperformed n027 (centered median, MAE 336.06), indicating the median window adds noise rather than reducing it. The long_lag case shows last obs 2024-04-27=163 vs its 364-day analogue 2023-04-29=37, a 4.4x ratio, suggesting this year's season is substantially stronger and the unscaled anchor of 123 underestimates the November target.", "title": "Scaled seasonal analogue for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "lag_days=203>60 so long-lag branch; anchor=2023-11-18 value=123; last obs 2024-04-27=163, its 364d analogue 2023-04-29=37, ratio=163/37=4.4 clipped to 2.0; forecast=123*2.0=246.0"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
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
