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
{"direction_id": "n027-d000", "hypothesis": "Averaging the last 3 week-over-week differences before applying damping reduces sensitivity to single-week spikes common in influenza data, yielding a more stable short-lag forecast when the most recent change is an outlier relative to the prior trend.", "implementation_instructions": "Read task.json and history.csv as in the parent. Compute lag_days = (target_end_date - last_observed_date).days. If lag_days <= 28: extract the last up-to-4 admission values from history (sorted by date). Compute the week-over-week differences (at most 3 diffs). If fewer than 2 values exist, fall back to the last value (or 0 if empty). smoothed_trend = mean of the available diffs (use 1 diff if only 2 values, same as parent). phi = 0.4. forecast = last + phi * smoothed_trend. If lag_days > 28: use the same multi-year seasonal average logic as the parent (iterate k=1..10, ref_k = target_end_date - 364*k days, find closest row within ±14 days, mean of found values; fallback to overall median). Clip to [0, inf], ensure finite. Write to ./working/prediction.json.", "rationale": "In the short_lag case the last two values are 15 and 55 (a +40 jump), but the two changes before that were +2 and +8. The single-step momentum (parent) extrapolates the full +40, while the 3-week average trend (+16.7) reflects a more moderate underlying rate of change, reducing over-extrapolation risk from a one-week anomaly.", "title": "Smoothed additive momentum (3-week average trend)", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Forecast is approximately 61.7 (55 + 0.4 * mean([2,8,40]) = 55 + 6.67), which is lower than the parent's 71 and positive."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 317.5914285714286. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Damped momentum for short-lag origins with multi-year seasonal average for long-lag origins.

Mechanism:
- Read task.json and history.csv.
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28:
    Let last = admissions of the last row, prev = admissions of the second-to-last row.
    Compute trend = last - prev.
    Set phi = 0.4 (damping factor).
    forecast = last + phi * trend.
    Fallback: if fewer than 2 rows in history, forecast = last row's value (or 0 if empty).
- If lag_days > 28: for k = 1, 2, 3, ..., compute ref_k = target_end_date - 364*k
    days. For each ref_k, find the row in history closest to ref_k within ±14 days.
    Collect all found admission values and take their mean. If no values found,
    fall back to overall median of history.
- Clip to [0, inf]. Ensure finite.

Applicability: For short-lag origins, the damped momentum captures short-term
directional change (growth or decline) that pure persistence discards. The
damping factor 0.4 captures partial momentum without over-extrapolating.
For long-lag origins, the multi-year seasonal average reduces variance from
year-to-year fluctuation.

Deviation from parent: Replaces pure persistence (last value) with damped
momentum (last + 0.4 * (last - prev)) for short-lag origins, as specified
by direction n012-d001.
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
    df = df.sort_values("date").reset_index(drop=True)

    # Compute lag in days
    lag_days = (target_end_date - df["date"].max()).days

    if lag_days <= 28:
        # Short lag: damped momentum
        if len(df) < 2:
            # Fallback: not enough data for trend
            if len(df) == 1:
                forecast = float(df["admissions"].iloc[-1])
            else:
                forecast = 0.0
        else:
            last = float(df["admissions"].iloc[-1])
            prev = float(df["admissions"].iloc[-2])
            trend = last - prev
            phi = 0.4
            forecast = last + phi * trend
    else:
        # Long lag: multi-year seasonal average
        values = []
        min_date = df["date"].min()

        k = 1
        while k <= 10:
            ref_k = target_end_date - pd.Timedelta(days=364 * k)

            # If ref_k is more than 14 days before the earliest date, stop
            if (min_date - ref_k).days > 14:
                break

            # Find closest date within ±14 days
            date_diffs = (df["date"] - ref_k).abs()
            mask = date_diffs <= pd.Timedelta(days=14)

            if mask.any():
                idx = date_diffs[mask].idxmin()
                values.append(float(df.loc[idx, "admissions"]))

            k += 1

        if values:
            forecast = float(np.mean(values))
        else:
            forecast = float(df["admissions"].median())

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
