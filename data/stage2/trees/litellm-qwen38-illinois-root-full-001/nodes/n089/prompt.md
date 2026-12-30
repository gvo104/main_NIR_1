# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n089. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n043-d001", "hypothesis": "For gap > 60 days, the parent's ratio of recent spring values to previous-year spring values is miscalibrated because spring (end-of-flu) and late-November (start-of-flu) have different seasonal dynamics. A peak-to-peak ratio across full seasons better captures year-over-year intensity change. Expected effect: more stable long-gap forecasts by using a ratio computed in a comparable seasonal context.", "implementation_instructions": "1. Read history.csv and task.json. Filter to date <= issue_date. 2. Compute gap. 3. If gap > 60: (a) Find prev_target = value at target_end_date - 364 days (nearest within 3 days). If unavailable, fallback to last_val. (b) Identify the most recent complete season window: from last_date going back 52 weeks. Find peak_current = max admissions in that window. (c) Identify the previous season window: 52-104 weeks before last_date. Find peak_prev = max admissions in that window. (d) If both peaks exist and peak_prev > 0: ratio = peak_current / peak_prev, clipped to [0.5, 2.0]. Else ratio = 1.0. (e) forecast = prev_target * ratio. (f) Cap to [0, 3 * max(1, prev_target, last_val)]. 4. If gap <= 60: use the parent's existing logic (0.5/0.5 blend for gap<=21, 0.7/0.3 for 22-60). 5. Ensure finite and nonnegative. Write to prediction.json. Fallback: if history < 10 rows or any computation yields NaN, output last_val (or 0.0 if no history).", "rationale": "The long_lag case (gap=203) has prev_target=72 (2023-11-18) and last observation=86 (2024-04-27, end of flu). The parent's ratio_recent is computed from the latest 3 paired dates, which fall in spring (end of flu season 2023-24). Applying a spring-to-spring ratio to a late-November target conflates two different seasonal phases. The 2023-24 season peaked around 216; comparing this to the 2022-23 peak gives a season-intensity ratio that is more appropriate for scaling a late-November anchor.", "title": "Peak-ratio seasonal anchor for long gaps", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-03-23", "2023-11-18"], "expected": "prev_target=72 (2023-11-18). peak_current (2023-24 season, ~52 weeks before 2024-04-27) should be >= 216. peak_prev (2022-23 season) is from earlier data. The forecast = 72 * ratio where ratio is clipped to [0.5, 2.0], so forecast is in [36, 144]. The forecast must be finite, nonnegative, and anchored to 72 (not to last_val=86)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 286.00891034620025. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Bounded year-over-year ratio prior for long gaps.

Mechanism: For each forecast origin, compute the gap between the last available
observation and the target end date. Use a ratio of recent current-year values
to their previous-year counterparts (up to 3 latest paired dates, nearest within
3 days) to scale the previous-year target value. The ratio is clipped to [0.25, 4]
to bound the forecast. Branching on gap:
- gap <= 21: blend last and seasonal (0.5/0.5)
- 22 <= gap <= 60: blend seasonal and last (0.7/0.3)
- gap > 60: use seasonal directly (or last if prev_target unavailable)
Final forecast is capped to [0, 4*max(1, last, prev_target, seasonal)].

Applicability: Designed to improve MAE on long-gap origins (161-203 days) where
the parent's fallback discards recent year-over-year level information. The ratio
captures the relative scale change between years without requiring a full model.

Deviation: None from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    task_path = "./input/task.json"
    with open(task_path, "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    history_path = "./input/history.csv"
    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only observations published by issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Handle edge case: empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Build date -> value mapping
    date_to_val = {}
    for _, row in df.iterrows():
        date_to_val[row["date"]] = float(row["admissions"])

    all_dates = df["date"].tolist()
    last_date = all_dates[-1]
    last_val = date_to_val[last_date]

    # Helper: get value at a target date with nearest-within-3-days tolerance
    def get_value(target_date):
        """Get value at target_date, allowing nearest within 3 days."""
        if target_date in date_to_val:
            return date_to_val[target_date]
        best_val = None
        best_dist = 4  # must be <= 3
        for d in all_dates:
            dist = abs((d - target_date).days)
            if dist <= 3 and dist < best_dist:
                best_dist = dist
                best_val = date_to_val[d]
        return best_val

    # Compute gap
    gap = (target_end_date - last_date).days

    # prev_target: value at target_end_date - 364 (nearest within 3 days)
    t364_date = target_end_date - pd.Timedelta(days=364)
    prev_target = get_value(t364_date)

    # Compute ratio_recent: up to 3 latest dates with paired values 364 days earlier
    current_vals = []
    paired_vals = []
    for d in reversed(all_dates):
        if len(current_vals) >= 3:
            break
        paired_date = d - pd.Timedelta(days=364)
        paired_val = get_value(paired_date)
        if paired_val is not None:
            current_vals.append(date_to_val[d])
            paired_vals.append(paired_val)

    if current_vals and paired_vals and sum(paired_vals) > 0:
        ratio_recent = (sum(current_vals) / len(current_vals)) / (
            sum(paired_vals) / len(paired_vals)
        )
    else:
        ratio_recent = 1.0

    # Clip ratio to [0.25, 4]
    ratio_recent = max(0.25, min(4.0, ratio_recent))

    # Compute seasonal
    if prev_target is not None:
        seasonal = prev_target * ratio_recent
    else:
        seasonal = last_val

    # Branch on gap
    if gap <= 21:
        forecast = 0.5 * last_val + 0.5 * seasonal
    elif gap <= 60:
        forecast = 0.7 * seasonal + 0.3 * last_val
    else:
        if prev_target is not None:
            forecast = seasonal
        else:
            forecast = last_val

    # Cap forecast to [0, 4*max(1, last, prev_target if available else 0, seasonal if available else 0)]
    cap_candidates = [1.0, last_val]
    if prev_target is not None:
        cap_candidates.append(prev_target)
    cap_candidates.append(seasonal)
    cap = 4.0 * max(cap_candidates)
    forecast = max(0.0, min(forecast, cap))

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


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
