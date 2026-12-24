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

sample_id: n079. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n038-d001", "hypothesis": "For h>4, the parent discards the current-season level in the last released observation; scaling the prior-year target by a bounded last-observation-to-52-week-prior ratio can capture a real year-to-year intensity shift, with the cap limiting extrapolation when that same-season signal is unreliable.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv, parse dates, sort by date, and keep rows with date <= issue_date. If empty, write 0.0. last_date/last_value are the final row. h = max(1, round((target_end_date - last_date).days / 7)). Define nearest(date) as the value of the closest history row within 28 days, else None. If h <= 4: scan rows from the end backwards; for the first row with nearest(row.date - 364 days) not None and > 0, set ratio = row_value / prior_value. Let target_prior = nearest(target_end_date - 364 days). If both ratio and target_prior exist, forecast = ratio * target_prior; otherwise forecast = last_value. If h > 4: target_prior = nearest(target_end_date - 364 days) and last_prior = nearest(last_date - 364 days). If target_prior, last_prior, and last_prior > 0 all exist, set ratio = min(max(last_value / last_prior, 0.5), 2.0) and forecast = target_prior * ratio. Else if target_prior exists, forecast = target_prior. Else forecast = median(admissions), or 0.0 if empty. Clip to 0.0 and write prediction.json deterministically.", "rationale": "long_lag shows a visible current-versus-prior spring level shift: 2024-04-27=163 versus supplied calendar row 2023-04-29=37, while the selected parent's long-lag branch only uses the prior-year target.", "title": "Bounded cross-season ratio long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"], "expected": "h=29; ratio from 2024-04-27/2023-04-29 is 163/37, clipped to 2.0; target analogue is 2023-11-18=123, so prediction is 246.0."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 397.8312391216683. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-ratio smoothed seasonal forecast for short-lag origins.

Mechanism:
- Compute h = max(1, round((target_end_date - last_obs_date).days / 7)).
- If h <= 4 (short-lag):
  a) For each of the last min(3, len(history)) observations, compute its
     52-week-prior date (obs_date - 364 days).
  b) For each, find the closest observation within 28 days. If found and
     prior_val > 0, compute ratio_i = obs_val / prior_val.
  c) Let valid_ratios be the list of successfully computed ratios.
  d) If len(valid_ratios) >= 1: mean_ratio = mean(valid_ratios). Find
     target_val (closest obs to target_end_date - 364 days within 28 days).
     forecast = mean_ratio * target_val.
  e) Fallback: if no valid ratios or target_val not found, use persistence
     (forecast = last_obs).
- If h > 4 (long-lag): use the parent's annual analogue logic (closest obs to
  target_end_date - 364 days; fallback to median if none within 28 days).
- Clip forecast to max(0, forecast). Write to ./working/prediction.json.

Rationale: Averaging the year-over-year ratio across the last 2-3 observations
reduces single-observation noise and produces a more stable short-lag forecast,
particularly when individual weeks show high variance (e.g., 55 vs 15 in
consecutive weeks). The parent's single-ratio method may over- or under-estimate
the true seasonal ratio if either point is noisy.

Deviation from plan: None. The implementation follows the direction exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_obs(history_dates, history_values, target_date, max_days=28):
    """Find the observation closest to target_date within max_days.

    Returns (value, found) where found is True if an observation within
    max_days exists.
    """
    date_diffs = (history_dates - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs.iloc[idx].days
    if min_diff_days <= max_days:
        return float(history_values[idx]), True
    return None, False


def main():
    # Read inputs
    with open("./input/task.json") as f:
        task = json.load(f)

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Fallback for empty history
    if len(history) == 0:
        forecast = 0.0
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs = float(history["admissions"].iloc[-1])
        admissions = history["admissions"].values.astype(float)
        dates = history["date"]

        # Compute horizon in weeks
        h = round((target_end_date - last_obs_date).days / 7)
        h = max(h, 1)

        if h <= 4:
            # Short-lag: multi-ratio smoothed seasonal forecast
            n_recent = min(3, len(history))
            valid_ratios = []

            for i in range(len(history) - n_recent, len(history)):
                obs_date = history["date"].iloc[i]
                obs_val = float(history["admissions"].iloc[i])
                prior_date = obs_date - pd.Timedelta(days=364)
                prior_val, prior_found = find_closest_obs(
                    dates, admissions, prior_date, max_days=28
                )
                if prior_found and prior_val > 0:
                    valid_ratios.append(obs_val / prior_val)

            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            target_val, target_found = find_closest_obs(
                dates, admissions, target_analogue_date, max_days=28
            )

            if len(valid_ratios) >= 1 and target_found:
                mean_ratio = float(np.mean(valid_ratios))
                forecast = mean_ratio * target_val
            else:
                # Fallback to persistence
                forecast = last_obs
        else:
            # Long-lag: annual analogue (parent logic)
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (history["date"] - target_analogue_date).abs()
            idx = date_diffs.idxmin()
            min_diff_days = date_diffs.iloc[idx].days

            if min_diff_days > 28:
                # Fallback to median if no close observation
                forecast = float(np.median(admissions))
            else:
                forecast = float(admissions[idx])

    forecast = max(0.0, float(forecast))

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
