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

sample_id: n013. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n005-d001", "hypothesis": "The annual analogue alone (MAE 9213.83 in n001) fails because flu season intensity varies substantially year-to-year. Scaling the annual analogue by a season-intensity ratio—computed as the median of week-over-week-year ratios from overlapping spring periods—corrects for inter-seasonal variation and should reduce error on the 7 long-lag origins (161-203 day gaps).", "implementation_instructions": "1. Read task.json and history.csv. Compute target_lag_days. 2. If target_lag_days > 14 and n_rows >= 55: Find the annual analogue (closest observation to target_end_date - 364 days), call it A. 3. Compute season-intensity ratio: For each observation d in the last 12 weeks of available history, find the observation closest to d - 364 days. If found and its value > 0, compute ratio r = admissions[d] / admissions[d-364]. Collect all such ratios. 4. If at least 3 valid ratios exist: ratio = clip(median(ratios), 0.5, 3.0). Prediction = A * ratio. 5. If fewer than 3 valid ratios: fall back to A (unscaled annual analogue). 6. If n_rows < 55: use median of all admissions (parent fallback). 7. If target_lag_days <= 14: use parent's linear trend logic unchanged. 8. Clip to max(0, prediction). Write to ./working/prediction.json.", "rationale": "In the long_lag case, the annual analogue for target 2024-11-16 maps to 2023-11-18 (admissions=3422). However, the 2023-24 season appears much stronger than 2022-23: comparing 2024-04-27 (2337) to 2023-04-29 (909) gives a ratio of ~2.57, indicating the current season is running ~2.5x stronger. An unscaled analogue of 3422 would significantly underpredict the November 2024 target.", "title": "Season-intensity ratio scaling for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"], "expected": "The ratio between 2024-04-27 (2337) and 2023-04-29 (909) is ~2.57. With multiple spring ratios available, the clipped median ratio should be in [1.5, 3.0]. The scaled forecast = 3422 * ratio should be substantially higher than the unscaled annual analogue of 3422, landing in the range [5000, 10000]."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6353.980952380951. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Short-term linear trend extrapolation for short-lag origins, with annual analogue
fallback for long-lag origins.

Mechanism:
- For short-lag origins (target_lag_days <= 14 and len(df) >= 4): Fit an OLS
  linear trend to the last min(6, len(df)) observations and extrapolate to the
  target date. This captures accelerating momentum during flu season ramp-up.
- For long-lag origins (target_lag_days > 14): Use the annual analogue (closest
  observation to target_end_date - 364 days).
- Fallbacks: If len(df) < 4, use last observed value. If fitted slope is negative,
  fall back to last observed value (avoid extrapolating a decrease into an
  uncertain future).

Applicability: The linear trend is most useful during the rising phase of flu
season where weekly admissions show clear positive momentum. The annual analogue
serves as a robust fallback when recent data is stale.

Deviation from plan: None material. The implementation follows the plan exactly.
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

    n_rows = len(df)
    last_date = df["date"].iloc[-1]
    target_lag_days = (target_end_date - last_date).days

    if target_lag_days <= 14 and n_rows >= 4:
        # Short-lag: linear trend extrapolation
        n_window = min(6, n_rows)
        window = df.tail(n_window)
        y = window["admissions"].values.astype(float)
        x = np.arange(n_window, dtype=float)

        # Fit OLS: y = a + b*x
        coeffs = np.polyfit(x, y, 1)
        b = coeffs[0]
        a = coeffs[1]

        if b < 0:
            # Declining trend: fall back to last observed value
            prediction = float(y[-1])
        else:
            # Extrapolate to target
            x_target = (n_window - 1) + round(target_lag_days / 7)
            prediction = a + b * x_target
            if prediction < 0:
                prediction = 0.0
    elif n_rows < 4:
        # Fallback: too few rows for any meaningful forecast
        prediction = float(df["admissions"].iloc[-1])
    elif n_rows < 55:
        # Long-lag but insufficient history for annual analogue
        prediction = float(df["admissions"].median())
    else:
        # Long-lag: annual analogue at 364-day (52-week) offset
        target_minus_52 = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - target_minus_52).abs()
        idx = date_diffs.idxmin()
        prediction = float(df.loc[idx, "admissions"])

    # Ensure finite and nonnegative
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
