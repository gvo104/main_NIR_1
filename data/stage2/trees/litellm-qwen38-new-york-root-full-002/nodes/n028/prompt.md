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

sample_id: n028. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n013-d000", "hypothesis": "Using the median of all observations within ±14 days of the 364-day anchor reduces sensitivity to a single anomalous week (holiday undercount, reporting spike), lowering MAE on the 7 long-lag origins where a single observation carries all the seasonal signal.", "implementation_instructions": "Steps: (1) Read task.json and history.csv as in the parent. (2) Compute lag_days = (target_end_date - last_observed_date).days. (3) If lag_days <= 60, use persistence (last value) unchanged. (4) If lag_days > 60, compute anchor = target_end_date - 364 days. (5) Find all rows where |date - anchor| <= 14 days. (6) If count >= 2, prediction = median of their admissions values. (7) If count == 1, prediction = that single value. (8) If count == 0, expand to ±28 days and repeat steps 6-7. (9) If still 0, fall back to median of admissions in target_month of (target_year - 1); if none, median of all admissions; if none, 0. (10) Clamp to >= 0, replace non-finite with 0. Required inputs: ./input/task.json, ./input/history.csv. Fallback chain ensures a finite nonnegative output in all cases including zero-denominator (empty history).", "rationale": "The parent selects one closest observation for long-lag; the long_lag calendar row 2023-11-18 (123) is only 2 days from the anchor 2023-11-16, so a single reporting anomaly in that week would directly become the forecast with no averaging to absorb it.", "title": "Long-lag: median of ±14-day window around 364-day anchor", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "Anchor is 2023-11-16; 2023-11-18 (value 123) is 2 days from anchor and in the ±14-day window. Prediction equals the median of all history rows with dates in [2023-11-02, 2023-11-30]; if 2023-11-18 is the only row in that window, prediction = 123."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 349.74285714285713. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Latest-value short-lag; unscaled 364-day analogue for long-lag.

Mechanism:
- Read ./input/task.json for issue_date and target_end_date.
- Read ./input/history.csv, keep rows with date <= issue_date, sort by date.
- If no rows remain, prediction = 0.
- Compute lag_days = (target_end_date - last_observed_date).days.
- Short-lag (lag_days <= 60): prediction = last observed admissions value (persistence).
  This avoids EWMA lag and uses the most recent released week as the most stable
  short-horizon predictor.
- Long-lag (lag_days > 60): anchor = target_end_date - 364 days. Find the closest
  observation within 14 days of anchor; if none, within 28 days. Use its admissions
  value directly (no peak scaling).
- Fallbacks (in order): median admissions in target_end_date.month of
  target_end_date.year - 1; median of all admissions; 0.
- Final clamp to >= 0, replace non-finite with 0.

Deviation from parent: Removes EWMA for short-lag (replaced with simple persistence)
and removes peak-ratio scaling for long-lag (uses raw 364-day analogue value).
This restores the simpler, more stable estimates that the direction specifies.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.to_datetime(task["issue_date"])
    target_end_date = pd.to_datetime(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only rows with date <= issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        dates = df["date"]
        values = df["admissions"].values.astype(float)
        last_date = dates.iloc[-1]
        last_val = float(values[-1])

        lag_days = (target_end_date - last_date).days

        if lag_days <= 60:
            # SHORT-LAG: persistence (most recent released week)
            prediction = last_val
        else:
            # LONG-LAG: unscaled 364-day calendar analogue
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diff = (dates - anchor).abs()

            annual_analogue = None

            # Try within ±14 days first
            mask_14 = date_diff <= pd.Timedelta(days=14)
            if mask_14.any():
                candidates = df[mask_14].copy()
                candidates["diff"] = (candidates["date"] - anchor).abs()
                closest_idx = candidates["diff"].idxmin()
                annual_analogue = float(df.loc[closest_idx, "admissions"])

            # Try within ±28 days
            if annual_analogue is None:
                mask_28 = date_diff <= pd.Timedelta(days=28)
                if mask_28.any():
                    candidates = df[mask_28].copy()
                    candidates["diff"] = (candidates["date"] - anchor).abs()
                    closest_idx = candidates["diff"].idxmin()
                    annual_analogue = float(df.loc[closest_idx, "admissions"])

            if annual_analogue is not None:
                prediction = annual_analogue
            else:
                # Fallback: median admissions in target month of previous year
                target_month = target_end_date.month
                prev_year = target_end_date.year - 1

                mask_month_prev = (df["date"].dt.month == target_month) & (
                    df["date"].dt.year == prev_year
                )
                if mask_month_prev.any():
                    prediction = float(df.loc[mask_month_prev, "admissions"].median())
                else:
                    # Fallback: median of all admissions
                    prediction = float(np.median(values))

    # Clamp to nonnegative and ensure finite
    prediction = float(prediction)
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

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
