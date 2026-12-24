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

sample_id: n093. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n045-d001", "hypothesis": "Averaging observations within ±7 days of the seasonal reference points (A and B) instead of using single closest points reduces sensitivity to single-week anomalies in the ratio, improving MAE on short-gap origins where the point ratio is distorted by an outlier week.", "implementation_instructions": "In the short-gap branch (gap_days <= 28, n >= 3): (1) target_minus_364 = target_end_date - 364 days. Collect all observations with |date - target_minus_364| <= 7 days. If at least one found, A = mean of their admissions; else A = None. (2) last_obs_minus_364 = last_date - 364 days. Collect all observations with |date - last_obs_minus_364| <= 7 days. If at least one found, B = mean of their admissions; else B = None. (3) If A is not None and B is not None and B > 0: forecast = last_obs * (A / B). (4) Fallback: forecast = last_obs (persistence). The long-gap branch is unchanged from parent. Clip to nonnegative, ensure finite.", "rationale": "The parent's short-gap ratio uses single-point A and B values. In the short_lag case, A=459 (2023-11-25) and B=231 (2023-11-11) give a ratio of ~1.99. If either point is a spike or dip relative to its neighbors, the ratio is biased. A ±7-day window average smooths this while preserving the seasonal trajectory signal that made n021 superior to n009.", "title": "Window-smoothed seasonal ratio for short-gap", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "Enters short-gap branch (gap=14≤28, n=111≥3). A_window covers [2023-11-18, 2023-12-02] and includes 2023-11-25 (459); B_window covers [2023-11-04, 2023-11-18] and includes 2023-11-11 (231). Forecast = 142 * (A_mean / B_mean) where A_mean ≥ 459*(1/count_A) and B_mean > 0; result is positive and finite."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 514.2752019249282. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Multi-year seasonal position mean for long-gap forecasting of weekly California
influenza hospital admissions.

Mechanism:
- Short-gap case (gap_days <= 28, n >= 3): Seasonal ratio scaling (unchanged from parent).
  (1) A = observation closest to (target_end_date - 364 days) within 14 days
  (2) B = observation closest to (last_obs_date - 364 days) within 14 days
  (3) If both A and B are found and B > 0: forecast = last_obs * (A / B)
  (4) Fallback: persistence (last observation value)

- Long-gap case (gap_days > 28 or n < 3): Multi-year seasonal position mean.
  (1) For y = 1, 2, 3: window_center_y = target_end_date - 364*y days
  (2) Collect all observations whose date falls within ±14 days of window_center_y
  (3) If total collected >= 2: forecast = mean of all collected values
  (4) If exactly 1 collected: forecast = that value
  (5) If 0 collected: fall back to parent's 50/50 blend of annual analogue
     and same-calendar-month mean

Rationale: The parent's same-month mean includes observations up to 2 weeks
away in seasonal position, diluting the signal. This direction uses a tighter
±14-day window around the exact seasonal position across multiple prior years,
yielding a more precise seasonal reference.

The forecast is clipped to be nonnegative and finite.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"
    output_path = "./working/prediction.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    os.makedirs("./working", exist_ok=True)

    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])
    gap_days = (target_end_date - last_date).days
    n = len(df)

    if gap_days <= 28 and n >= 3:
        # Short-gap: Seasonal ratio scaling (unchanged from parent)
        target_minus_364 = target_end_date - pd.Timedelta(days=364)
        diffs_a = (df["date"] - target_minus_364).abs()
        idx_a = diffs_a.idxmin()
        min_diff_a = diffs_a.loc[idx_a]

        if min_diff_a <= pd.Timedelta(days=14):
            A = float(df["admissions"].iloc[idx_a])
        else:
            A = None

        last_obs_minus_364 = last_date - pd.Timedelta(days=364)
        diffs_b = (df["date"] - last_obs_minus_364).abs()
        idx_b = diffs_b.idxmin()
        min_diff_b = diffs_b.loc[idx_b]

        if min_diff_b <= pd.Timedelta(days=14):
            B = float(df["admissions"].iloc[idx_b])
        else:
            B = None

        if A is not None and B is not None and B > 0:
            forecast = last_obs * (A / B)
        else:
            forecast = last_obs
    else:
        # Long-gap: Multi-year seasonal position mean
        collected = []
        for y in range(1, 4):
            window_center = target_end_date - pd.Timedelta(days=364 * y)
            window_start = window_center - pd.Timedelta(days=14)
            window_end = window_center + pd.Timedelta(days=14)
            mask = (df["date"] >= window_start) & (df["date"] <= window_end)
            rows = df[mask]
            for _, row in rows.iterrows():
                collected.append(float(row["admissions"]))

        if len(collected) >= 2:
            forecast = float(np.mean(collected))
        elif len(collected) == 1:
            forecast = collected[0]
        else:
            # Fallback: parent's original long-gap logic (50/50 blend)
            target_minus_364 = target_end_date - pd.Timedelta(days=364)
            diffs = (df["date"] - target_minus_364).abs()
            idx = diffs.idxmin()
            min_diff = diffs.loc[idx]

            if min_diff <= pd.Timedelta(days=14):
                analogue = float(df["admissions"].iloc[idx])
            else:
                k = min(4, n)
                analogue = float(df["admissions"].iloc[-k:].mean())

            target_month = target_end_date.month
            same_month_mask = df["date"].dt.month == target_month
            same_month_rows = df[same_month_mask]

            if len(same_month_rows) >= 2:
                seasonal_mean = float(same_month_rows["admissions"].mean())
            else:
                seasonal_mean = analogue

            forecast = 0.5 * analogue + 0.5 * seasonal_mean

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    prediction = {"prediction": float(forecast)}
    with open(output_path, "w") as f:
        json.dump(prediction, f)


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
