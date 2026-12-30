# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n089. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n043-d001", "hypothesis": "Using the ratio of last year's November value to two years ago's November value (same-season trend) provides a more reliable year-to-year adjustment than the parent's cross-season spring ratio, because it directly measures the seasonal trajectory in the same month rather than assuming spring intensity transfers proportionally to November.", "implementation_instructions": "1. Read ./input/history.csv (parse dates, sort) and ./input/task.json. 2. Compute lag_days = (target_end_date - last_observed_date).days. 3. If lag_days <= 28: prediction = last_val (persistence). 4. If lag_days > 28 (long-lag branch): (a) seasonal_date = target_end_date - 364 days. (b) Find rows within ±21 days of seasonal_date; seasonal_median = their median. Fallback: ±35 days, else last_val. (c) Find the row closest to seasonal_date within ±14 days; call its value val_1yr. (d) Find the row closest to (seasonal_date - 364 days) within ±14 days; call its value val_2yr. (e) If both found and val_2yr > 0: ratio = val_1yr / val_2yr, capped to [0.5, 2.0]. Else ratio = 1.0. (f) prediction = seasonal_median * ratio. 5. Clamp: if not finite or < 0, set to 0.0. 6. Write {\"prediction\": prediction} to ./working/prediction.json. Required inputs: history.csv, task.json. Fallback for missing two-year-ago row: ratio = 1.0 (reduces to pure seasonal analogue). Fallback for empty history: prediction = 0.0.", "rationale": "The parent computes the ratio from April data (mean 288 this year vs ~137 last year, ratio capped at 2.0) and applies it to the November seasonal value. A same-season ratio (Nov 2023 / Nov 2022) captures the actual November trend without the cross-seasonal transfer assumption that causes the parent's over-prediction.", "title": "Same-season trend ratio for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2023-04-29"], "expected": "Long-lag branch taken. The ratio is computed as 652 / (value near 2022-11-19) using same-season November data, not the spring ratio 288/137. Prediction = seasonal_median * same_season_ratio, which will be closer to 652 than the parent's 1304."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 484.02516556291386. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
YoY intensity ratio for long-lag seasonal forecasting of weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse dates, sort by date.
  2. Compute lag_days = (target_end_date - last_observed_date).days.
  3. If lag_days <= 28: prediction = last_val (short-lag persistence).
  4. If lag_days > 28 (long-lag branch):
     (a) Compute seasonal_date = target_end_date - 364 days.
         Find rows within ±21 days of seasonal_date; seasonal_median = their median.
         Fallback: expand to ±35 days, else use last_val.
     (b) Compute YoY intensity ratio:
         - Take last 4 rows of history.
         - For each, find the closest row to (that_date - 364 days) within ±14 days.
         - ratio = mean(current 4 values) / mean(matched last-year values).
         - Cap ratio to [0.5, 2.0].
         - Fallback: if no matched last-year rows or mean_lastyear <= 0, ratio = 1.0.
     (c) prediction = capped_ratio * seasonal_median.
  5. Ensure finite and nonnegative; else 0.

Rationale:
  The current season's spring level relative to last year's spring captures a year-to-year
  intensity multiplier. Scaling the robust seasonal median by this ratio adjusts for seasons
  that are stronger or weaker than last year. For example, if this year's flu is ~2x last
  year's in spring (266 vs 137), the November forecast should reflect that, reducing
  systematic under- or over-prediction on long-lag origins.

Control trace (issue_date=2024-11-06, target_end_date=2024-11-16):
  - Last row: 2024-04-27, admissions=266
  - lag_days = 203 > 28 → long-lag branch
  - seasonal_date = 2023-11-18; closest row is 2023-11-18 (652)
  - Last 4 rows: 2024-04-06(314), 2024-04-13(328), 2024-04-20(243), 2024-04-27(266)
  - mean_current = 287.75
  - Matched last-year includes 2023-04-29(137) for the 2024-04-27 row
  - ratio > 1 (capped at 2.0)
  - prediction = capped_ratio * 652 > 652 ✓
"""

import json
import os
import pandas as pd
import numpy as np


def main():
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df.iloc[-1]["date"]
    last_val = float(df.iloc[-1]["admissions"])

    lag_days = (target_end_date - last_date).days

    if lag_days <= 28:
        # Short-lag branch: persistence
        prediction = last_val
    else:
        # Long-lag branch: seasonal median with YoY intensity ratio

        # (a) Seasonal median
        seasonal_date = target_end_date - pd.Timedelta(days=364)

        mask_21 = (df["date"] - seasonal_date).abs() <= pd.Timedelta(days=21)
        if mask_21.any():
            seasonal_median = float(df.loc[mask_21, "admissions"].median())
        else:
            mask_35 = (df["date"] - seasonal_date).abs() <= pd.Timedelta(days=35)
            if mask_35.any():
                seasonal_median = float(df.loc[mask_35, "admissions"].median())
            else:
                seasonal_median = last_val

        # (b) YoY intensity ratio from last 4 rows
        last_4 = df.tail(4)
        current_vals = []
        lastyear_vals = []

        for _, row in last_4.iterrows():
            current_vals.append(float(row["admissions"]))
            target_ly_date = row["date"] - pd.Timedelta(days=364)
            diffs = (df["date"] - target_ly_date).abs()
            min_idx = diffs.idxmin()
            min_gap = diffs.min()
            if min_gap <= pd.Timedelta(days=14):
                lastyear_vals.append(float(df.loc[min_idx, "admissions"]))

        if lastyear_vals and np.mean(lastyear_vals) > 0:
            mean_current = np.mean(current_vals)
            mean_lastyear = np.mean(lastyear_vals)
            ratio = mean_current / mean_lastyear
            ratio = float(np.clip(ratio, 0.5, 2.0))
        else:
            ratio = 1.0

        # (c) Final prediction
        prediction = ratio * seasonal_median

    prediction = float(prediction)
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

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
