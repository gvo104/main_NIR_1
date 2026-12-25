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

sample_id: n058. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n028-d000", "hypothesis": "Averaging the last two released weeks reduces sensitivity to single-week reporting noise (holiday undercounts, data revision spikes) while preserving the seasonal trend signal. Expected to reduce MAE on the 28 short-lag origins where the final week is an outlier relative to the prior week.", "implementation_instructions": "Read ./input/task.json for issue_date and target_end_date. Read ./input/history.csv, parse dates, keep rows with date <= issue_date, sort by date. If no rows, prediction = 0. Compute lag_days = (target_end_date - last_observed_date).days. If lag_days <= 60: if len(df) >= 2, prediction = mean of the last two admissions values; else prediction = the single value. If lag_days > 60: use the parent's long-lag logic (median of ±14-day window around 364-day anchor, expand to ±28 if empty, fallback to median of all values). Clamp to >= 0, replace non-finite with 0. Write to ./working/prediction.json.", "rationale": "In the short_lag fixed input, the last two values are 15 (2024-11-02) and 55 (2024-11-09), a 3.7x jump in one week. Such jumps in weekly influenza admissions can reflect reporting artifacts rather than true demand step-changes, making the raw last value a noisy predictor.", "title": "Short-lag: 2-week mean", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-02", "2024-11-09"], "expected": "prediction equals 35.0 (mean of 15 and 55)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 350.0571428571429. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Long-lag: median of ±14-day window around 364-day anchor.

Mechanism:
- Read ./input/task.json for issue_date and target_end_date.
- Read ./input/history.csv, keep rows with date <= issue_date, sort by date.
- If no rows remain, prediction = 0.
- Compute lag_days = (target_end_date - last_observed_date).days.
- Short-lag (lag_days <= 60): prediction = last observed admissions value (persistence).
- Long-lag (lag_days > 60): anchor = target_end_date - 364 days. Find ALL observations
  within ±14 days of anchor. If count >= 2, prediction = median of their admissions.
  If count == 1, prediction = that single value. If count == 0, expand to ±28 days
  and apply the same logic.
- Fallbacks (in order): median admissions in target month of previous year;
  median of all admissions; 0.
- Final clamp to >= 0, replace non-finite with 0.

Deviation from parent: Instead of selecting the single closest observation to the
364-day anchor, this implementation takes the median of ALL observations within
the ±14-day window. This reduces sensitivity to a single anomalous week (holiday
undercount, reporting spike) on long-lag origins where few observations carry the
seasonal signal.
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
            # LONG-LAG: median of ±14-day window around 364-day anchor
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diff = (dates - anchor).abs()

            prediction = None

            # Try within ±14 days first
            mask_14 = date_diff <= pd.Timedelta(days=14)
            if mask_14.any():
                window_values = df.loc[mask_14, "admissions"].values.astype(float)
                if len(window_values) >= 2:
                    prediction = float(np.median(window_values))
                elif len(window_values) == 1:
                    prediction = float(window_values[0])

            # Try within ±28 days if ±14 yielded nothing
            if prediction is None:
                mask_28 = date_diff <= pd.Timedelta(days=28)
                if mask_28.any():
                    window_values = df.loc[mask_28, "admissions"].values.astype(float)
                    if len(window_values) >= 2:
                        prediction = float(np.median(window_values))
                    elif len(window_values) == 1:
                        prediction = float(window_values[0])

            if prediction is None:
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
