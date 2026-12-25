# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n079. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n038-d001", "hypothesis": "For 161-203-day-lag origins, last data are from spring while target is late fall. Multiply the closest prior-year same-week value by a recent-year/spring prior-year level ratio. Expected effect: lower MAE on long-lag origins when current-year severity differs from last year; if levels match, it reduces to the parent seasonal naive.", "implementation_instructions": "Replace only target_lag_days > 28. Parse/filter as above. Anchor: closest row to target_end_date - 364 days; if within 14 days use it, else mean of same month in prior year, else overall mean; if no rows use 0. current window: rows > last_date - 91 days and <= last_date. prior window: rows > (last_date - 364 days) - 91 days and <= (last_date - 364 days). ratio = mean(current)/mean(prior) when both windows are nonempty and prior mean > 1e-9; otherwise ratio = 1; clip ratio to [0.25, 4.0]. prediction = anchor * ratio; if nonfinite use anchor; if nonfinite anchor use overall mean; clip to >=0. Keep short-lag persistence unchanged. Required inputs: history.csv and task.json. Fallbacks handle empty windows, zero prior denominator, and missing anchor.", "rationale": "long_lag has 2023-11-18=360 as the closest prior-year anchor, while 2024-04-27=151 versus 2023-04-29=26 shows a large year-over-year spring level shift that the parent's unadjusted seasonal naive ignores.", "title": "Long-lag seasonal anchor with YoY level scaling", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2023-04-29"], "expected": "lag=203, so the long branch uses 2023-11-18=360 as anchor; the ratio endpoints 2024-04-27=151 and 2023-04-29=26 are available, so it writes a finite nonnegative scaled forecast, not n008's unadjusted 360 unless the clipped ratio equals 1."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 516.0285714285715. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-adaptive forecasting for weekly California influenza hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observed_date).days
- If target_lag_days <= 28: forecast = y[-1] (the last observation, i.e. persistence).
  Rationale: flu admissions exhibit trending behavior (rising/falling season)
  where the most recent observation best captures the current direction.
  Averaging dilutes this signal and worsens MAE (n008 scored 516.03 vs n018's 781.01).
- If target_lag_days > 28: forecast = admissions from the row whose date is
  closest to target_end_date - 364 days (seasonal naive / same-week-last-year).
  Rationale: for long-lag origins the last observation is stale; the annual
  cycle provides the strongest available signal without trend extrapolation.
- Fallback for long-lag case: if the closest row is more than 14 days from
  target_minus_52w (seasonal gap), use the mean of observations from the same
  calendar month in the prior year; if that set is empty, use the overall mean.
- Forecast is clipped to nonnegative and checked for finiteness.

Applicability: Designed for the observed validation regime where 28 origins
have ~14-day lag (persistence captures the current trend level) and 7
origins have 161-203 day lag (seasonal naive captures the annual cycle).

Deviation from parent: Replaces the 4-week mean with last-observation
persistence for the short-lag branch, based on empirical evidence that
trending behavior makes the most recent value a better 14-day-ahead predictor.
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

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    last_observed_date = dates[-1]
    target_lag_days = (target_end_date - last_observed_date).days

    if target_lag_days <= 28:
        # Short lag: persistence (last observation)
        prediction = float(y[-1])
    else:
        # Long lag: seasonal naive (same week last year)
        target_minus_52w = target_end_date - pd.Timedelta(days=364)
        date_diffs = np.abs((dates - target_minus_52w).days).values
        idx = int(np.argmin(date_diffs))

        if date_diffs[idx] <= 14:
            prediction = float(y[idx])
        else:
            # Fallback: mean of same calendar month in the prior year
            target_month = target_end_date.month
            target_year = target_end_date.year
            mask = (df["date"].dt.month == target_month) & (
                df["date"].dt.year == target_year - 1
            )
            if mask.any():
                prediction = float(y[mask.values].mean())
            else:
                prediction = float(np.mean(y))

    # Clip to nonnegative
    prediction = max(0.0, prediction)

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = float(np.mean(y))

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
