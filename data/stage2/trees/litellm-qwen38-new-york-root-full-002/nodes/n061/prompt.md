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

sample_id: n061. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n029-d001", "hypothesis": "Long-lag parent relies on the unscaled 364-day target analogue. When the last observed level is far above the same prior-year date, the analogue may understate a stronger current seasonal regime; a 20% blend toward the last observed value under that condition should reduce bias with limited risk in normal years.", "implementation_instructions": "Implement as a standalone variant of the parent. Read task.json and history.csv; keep rows with date <= issue_date, sort by date. If no rows, predict 0. Compute lag_days = target_end_date - last_observed_date. For lag_days > 60: find A as the closest value to target_end_date - 364 within 14 days, then within 28 days; if A is missing, use the parent fallbacks (median target-month previous-year value, median all values, 0). If A is found, let L be the last observed value and D the last observed date. Find B as the closest value to D - 364 within 14 days, then within 28 days. If B exists, B > 0, and L > 2 * B, predict 0.8 * A + 0.2 * L; otherwise predict A. For lag_days <= 60, use the parent short-lag logic unchanged. Fallbacks: if B is missing or B == 0, use A; if L is non-finite, use A; replace non-finite outputs with 0 and clamp to >= 0.", "rationale": "In long_lag, the last observed 2024-04-27=163 is much higher than the prior-year comparable 2023-04-29=37, while the prior-year target analogue is 2023-11-18=123; the parent would output 123 and discard the 163 versus 37 contrast.", "title": "Long-lag current-season severity nudge", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"], "expected": "lag>60 branch; A=123 from 2023-11-18, L=163 from 2024-04-27, B=37 from 2023-04-29; L>2B, output 0.8*123 + 0.2*163 = 131.0."}}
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
Short-lag: mean of last 2 when both below 30; long-lag: unscaled 364-day analogue.

Mechanism:
- Read ./input/task.json for issue_date and target_end_date.
- Read ./input/history.csv, keep rows with date <= issue_date, sort by date.
- If no rows remain, prediction = 0.
- Compute lag_days = (target_end_date - last_observed_date).days.
- Short-lag (lag_days <= 60):
  - If len(df) >= 2 and last_value < 30 and second_last_value < 30:
    prediction = (last_value + second_last_value) / 2.0
  - Else: prediction = last_value (persistence)
- Long-lag (lag_days > 60): unscaled 364-day calendar analogue (unchanged from parent).
- Fallbacks: median admissions in target month of previous year; median of all; 0.
- Final clamp to >= 0, replace non-finite with 0.

Rationale: For low-admission weeks (< 30), Poisson counting noise makes a single
observation unreliable; averaging with the previous week reduces variance and
improves MAE on short-lag origins in the low-admission or early-season regime.
The threshold of 30 separates the noise-dominated regime (where averaging helps)
from the signal-dominated regime (where persistence is optimal).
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
            # SHORT-LAG: mean of last 2 when both below 30, else persistence
            if len(df) >= 2:
                second_last_val = float(values[-2])
                if last_val < 30 and second_last_val < 30:
                    prediction = (last_val + second_last_val) / 2.0
                else:
                    prediction = last_val
            else:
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
