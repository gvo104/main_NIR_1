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

sample_id: n085. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n041-d001", "hypothesis": "The aggregate path shows the linear-trend parent is worse than earlier lag-adaptive variants, and the released long case has a stale last observation but a strong prior-year seasonal anchor. Use persistence for target_lag_days <=28 and a trend-free harmonic annual model for target_lag_days >28. The harmonic fit uses only past calendar phase, so it can forecast stale targets without unbounded trend extrapolation; expected to reduce long-lag MAE while the short branch avoids slope overfitting.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse and sort dates. Let last_observed_date be the maximum date and target_lag_days=(target_end_date-last_observed_date).days. If target_lag_days <= 28: prediction=last observed admissions (persistence); if no history, prediction=0. If target_lag_days > 28: let d=(date-first_observed_date).days for all history rows and target_d=(target_end_date-first_observed_date).days. Fit admissions to intercept, sin(2*pi*d/364), and cos(2*pi*d/364) using np.linalg.lstsq. These features are known from past dates and the target calendar date only, so no future observations are used. prediction=intercept+sin/cos terms at target_d. If n<8, the fit is unavailable or nonfinite, or prediction<0, fall back to the parent long multi-year seasonal average: mean rows within 14 days of target_end_date-364*k for k=1..9, else overall mean. Fallbacks: if history is empty write 0; if prediction is nonfinite after fallback use overall mean or 0; clip to 0. No division is used, so no zero-denominator case. Deterministic and below the time limit.", "rationale": "long_lag has target_end_date 2024-11-16, stale last row 2024-04-27=151, and calendar row 2023-11-18=360, a 364-day-prior seasonal anchor for the target.", "title": "Persistence short, trend-free harmonic long", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "target_lag_days=203 >28 selects the long branch; 2024-11-16 is 364 days after 2023-11-18, so the 364-day harmonic phase matches the 2023-11-18=360 anchor, and output is finite nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 675.5685941043082. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Linear trend extrapolation for short-lag origins with multi-year seasonal
average for long-lag origins, for weekly California influenza hospital
admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observed_date).days
- If target_lag_days <= 28 (short lag):
  - Take the last n_recent = min(8, len(history)) observations.
  - Fit linear regression y = a + b*x where x = 0, 1, ..., n_recent-1.
  - Compute weeks_ahead = (target_end_date - last_observed_date).days / 7.
  - prediction = a + b * (n_recent - 1 + weeks_ahead).
  - If n_recent < 4, fall back to persistence (last observed value).
  - Clip to nonnegative.
- If target_lag_days > 28 (long lag):
  - Multi-year seasonal average (same as parent): for k = 1, 2, ...,
    find all history rows within ±14 days of target_end_date - 364*k.
    Prediction = mean of all collected values.
  - Fallback to overall mean if no values found.

Deviation from parent: Replaces the flat persistence forecast for short-lag
origins with a linear trend extrapolation. The hypothesis is that during
rising or falling influenza seasons, the slope of recent admissions captures
the direction of travel and will be closer to the target than the last
observed value alone.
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
        # Short lag: linear trend extrapolation
        n_recent = min(8, n)
        if n_recent < 4:
            # Fallback: persistence when too few observations for a reliable slope
            prediction = float(y[-1])
        else:
            y_recent = y[-n_recent:]
            x = np.arange(n_recent, dtype=float)

            # Fit linear regression: y = a + b*x
            coeffs = np.polyfit(x, y_recent, 1)
            b = coeffs[0]  # slope
            a = coeffs[1]  # intercept

            weeks_ahead = (target_end_date - last_observed_date).days / 7.0
            prediction = a + b * (n_recent - 1 + weeks_ahead)
    else:
        # Long lag: multi-year seasonal average
        collected_values = []
        first_date = dates[0]

        for k in range(1, 10):
            anchor_date = target_end_date - pd.Timedelta(days=364 * k)

            # Stop if even the latest possible matching date is before
            # the first observation — no further k will yield matches
            if anchor_date + pd.Timedelta(days=14) < first_date:
                break

            date_diffs = np.abs((dates - anchor_date).days).values
            mask = date_diffs <= 14
            if mask.any():
                collected_values.extend(y[mask].tolist())

        if collected_values:
            prediction = float(np.mean(collected_values))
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
