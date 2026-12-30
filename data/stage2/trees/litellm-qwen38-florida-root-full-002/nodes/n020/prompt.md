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

sample_id: n020. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n009-d000", "hypothesis": "The week-over-week seasonal progression from last year (ratio of last-year target-week to last-year same-position-as-last-obs) applied to the current last observation captures both the current year's magnitude and the expected seasonal acceleration. Expected to reduce MAE on the 28 short-gap origins by adapting to the current level rather than assuming zero change (persistence) or the same absolute level as last year (raw analogue).", "implementation_instructions": "1. Read task.json for target_end_date; read history.csv. 2. Compute gap = (target_end_date - last_obs_date).days. 3. If gap <= 28 (short-gap branch): a) Compute target_analogue_date = target_end_date - 364 days. Find the history row closest to target_analogue_date within ±7 days; call its value A. b) Compute lastobs_analogue_date = last_obs_date - 364 days. Find the history row closest to lastobs_analogue_date within ±7 days; call its value B. c) If both A and B are found and B > 0: prediction = last_obs_value * (A / B). d) Fallback if B is not found or B == 0: use persistence (last_obs_value). e) Fallback if A is not found: use persistence. 4. If gap > 28 (long-gap branch): use the damped analogue from direction 2 (0.5 * analogue + 0.5 * last_obs). 5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json. Fallback for empty history: output 0.0.", "rationale": "The parent uses pure persistence for short-gap origins, discarding the seasonal progression signal. The 364-day analogue for the target (2023-11-25, value 701) and for the last-obs position (2023-11-11, value 462) are both available in the short_lag calendar_rows, giving a ratio of ~1.52 that encodes the expected weekly increase during this phase of the flu season.", "title": "Seasonal ratio for short-gap origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Seasonal ratio branch taken: prediction = 347 * (701/462) ≈ 526.4, using last_obs=347 (2024-11-09), last-year-same-position=462 (2023-11-11), last-year-target=701 (2023-11-25)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 416.54285714285714. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
364-day annual analogue for long-gap origins, with persistence for short-gap origins.

Mechanism:
1. Read task.json to get target_end_date. Read history.csv.
2. Compute gap = (target_end_date - last_observation_date).days.
3. If gap <= 28: prediction = last observation's admissions value (persistence).
4. If gap > 28: compute analogue_date = target_end_date - 364 days. Find the history row
   whose date is closest to analogue_date (within ±7 days). If found, prediction = that
   row's admissions. If no row within ±7 days, fall back to month/week-of-month matching
   (same as parent). If no match at all, use overall mean.
5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json.
Fallback: if history is empty, output 0.0.

This approach captures the exact seasonal phase from the previous year (preserving
day-of-week via 364-day offset), which is a cleaner signal than averaging all
same-month/same-week-of-month rows across years that may reflect very different
flu seasons.
"""

import json
import math
import os
import pandas as pd


def week_of_month(day_of_month):
    """Compute week-of-month as ceil(day_of_month / 7)."""
    return math.ceil(day_of_month / 7)


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # If history is empty, output 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Sort by date to ensure last row is the most recent
    df = df.sort_values("date").reset_index(drop=True)

    last_obs_date = df["date"].iloc[-1]
    gap = (target_end_date - last_obs_date).days

    if gap <= 28:
        # Persistence: use last observation
        prediction = float(df["admissions"].iloc[-1])
    else:
        # Annual analogue branch
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Find the row closest to analogue_date within ±7 days
        date_diff = (df["date"] - analogue_date).abs()
        min_diff_idx = date_diff.idxmin()
        min_diff = date_diff.loc[min_diff_idx]

        if min_diff <= pd.Timedelta(days=7):
            prediction = float(df["admissions"].loc[min_diff_idx])
        else:
            # Fallback: month/week-of-month matching (same as parent)
            M = target_end_date.month
            W = week_of_month(target_end_date.day)

            df["month"] = df["date"].dt.month
            df["dom"] = df["date"].dt.day
            df["wom"] = df["dom"].apply(week_of_month)

            matches = df[(df["month"] == M) & (df["wom"] == W)]

            if len(matches) > 0:
                prediction = float(matches["admissions"].mean())
            else:
                # Further fallback: overall mean
                prediction = float(df["admissions"].mean())

    # Ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = float(df["admissions"].mean())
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
