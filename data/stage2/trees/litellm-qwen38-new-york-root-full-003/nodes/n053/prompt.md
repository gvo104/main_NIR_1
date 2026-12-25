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

sample_id: n053. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n025-d001", "hypothesis": "For lag_days > 28, the parent's single same-week-last-year analogue discards the year-over-year change in seasonal amplitude visible in the most recently completed season. Scaling the annual base by a capped ratio of the latest observation to the same calendar week one year earlier should improve the 7 long-lag origins and make forecasts vary with both target date and recent season intensity.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv. If empty, write 0. Sort by date. Compute lag_days = (target_end_date - max(date)).days. If lag_days <= 28, keep the parent short branch: mean of last up to 3 rows. If lag_days > 28: base = admissions of the row closest to target_end_date - 364 days. Let d = max(date). recent = admissions at d. prior_date = d - 364 days; prior = admissions of the row closest to prior_date. If prior > 0 and recent is finite, ratio = recent / prior; otherwise ratio = 1. Clip ratio to [0.5, 1.5]. Forecast = base * ratio. If base is missing or nonfinite, fallback to the median of rows within 14 days of target_end_date - 364 days, else 0. Clip to 0 and replace nonfinite with 0.", "rationale": "long_lag shows 2023-11-18=123 as the direct annual reference, while 2024-04-27=163 is much larger than 2023-04-29=37, providing an unused positive amplitude-trend signal for the 2024-25 target.", "title": "Long-lag amplitude-trend calibrated annual analogue", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2023-04-29"], "expected": "lag_days=203 selects the long branch; base=123, raw ratio=163/37>1.5, capped ratio=1.5, forecast=184.5, not the parent's unadjusted 123."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 503.9142857142857. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Single-point annual analogue for long-lag branch of NY influenza hospital admissions forecasting.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28: the most recent observations capture the current level well.
  Forecast = mean of the last 3 weeks (or fewer if history has <3 rows).
- If lag_days > 28: the annual analogue is more appropriate since recent data
  may be from a different season. Compute ref_date = target_end_date - 364 days.
  Find the single row in history whose date is closest to ref_date (minimum
  absolute date difference). Use that row's admissions value as the forecast.
  Fallback: if history is empty, forecast = 0.0.

Applicability: This improves on the parent (MAE 506.10) by using a single
closest-week analogue instead of a ±14-day windowed mean. The wider window
can include weeks on the wrong side of the seasonal peak, diluting the
reference level. The single-point approach is more precise for the 7 long-lag
origins (lag 161-203 days) where the annual analogue branch is used. The
short-lag branch (28 of 35 origins) is unchanged from the parent.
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

    # Fallback: if history is empty
    if df.empty:
        forecast = 0.0
    else:
        # Compute lag between last observation and target
        last_date = df["date"].max()
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            # Recent-data branch: mean of last 3 rows (or fewer if history is short)
            n = min(3, len(df))
            forecast = float(df["admissions"].tail(n).mean())
        else:
            # Seasonal analogue branch: single closest row to ref_date
            ref_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - ref_date).abs()
            idx = date_diffs.idxmin()
            forecast = float(df.loc[idx, "admissions"])

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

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
