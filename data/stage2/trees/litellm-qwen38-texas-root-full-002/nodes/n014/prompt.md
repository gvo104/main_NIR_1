# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n014. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n006-d000", "hypothesis": "Scaling the prior-year target value by the ratio of recent weeks' mean to their prior-year equivalents captures season-to-season level shifts. When the current season is running above or below last year, the raw seasonal naive is biased; the ratio corrects for this. Expected to reduce MAE on short-lag origins where the last observation is in the same season as the target.", "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. Compute prior_year_target = target_end_date - 365 days. Find the closest observation to prior_year_target within 14 days; call its value S. If none found, fall back to median of last 12. 3. Compute lag_days = (target_end_date - last_obs_date).days. 4. If lag_days <= 42: compute the smoothed ratio. Take the last min(4, n) observations. For each, find the closest observation to (obs_date - 365 days) within 14 days. If at least 2 of the 4 prior-year equivalents are found, compute R = mean(current values) / mean(found prior-year values). If R is finite and 0.1 <= R <= 10, forecast = S * R. Otherwise fall back to S. 5. If lag_days > 42: forecast = S (seasonal naive, same as parent). 6. Fallbacks: if n == 0, prediction = 0. If S is not found, use median of last 12. Ensure output is finite and nonnegative.", "rationale": "The parent uses only the prior-year target value (e.g., 534 at 2023-11-25) and discards the recent level entirely. In the short_lag case, the last 4 weeks (46, 63, 95, 182) average ~97 while the prior-year equivalent (2023-11-11) is 427, suggesting the current season is running well below last year. The parent's forecast of 534 ignores this discrepancy.", "title": "Smoothed seasonal ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Ratio branch taken (lag=14 <= 42). S=534 (from 2023-11-25). Last obs 182 at 2024-11-09, prior-year equivalent 427 at 2023-11-11. R < 1, so forecast < 534."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 470.77142857142854. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal naive forecast (prior-year same-week) for weekly Texas influenza hospital admissions.

Mechanism: Compute the prior-year target date (target_end_date - 365 days).
Find the observation in history whose date is closest to this prior-year target.
If the closest observation is within 14 days, use its value as the forecast.
Otherwise, fall back to the median of the last min(12, n) observations.

Applicability: Works for all forecast origins (both short-lag and long-lag).
The seasonal naive approach leverages the recurring annual pattern in influenza
hospitalizations, which is more reliable than trend extrapolation for this domain.

Deviation from parent: Replaces the 6-week linear trend extrapolation with a
direct seasonal anchor. The parent's trend extrapolation (MAE 538.4) was worse
than the persistence baseline (MAE 514.3), indicating that extrapolating a
noisy short trend adds error rather than reducing it. The prior-year same-week
value captures the seasonal level directly without introducing trend noise.
"""

import json
import math
import os

import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to observations available by target_end_date
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Compute prior-year target date
        prior_year_target = target_end_date - pd.Timedelta(days=365)

        # Find the observation closest to prior_year_target
        date_diffs = (df["date"] - prior_year_target).abs()
        min_diff_idx = date_diffs.idxmin()
        min_diff_days = int(date_diffs.loc[min_diff_idx].days)

        if min_diff_days <= 14:
            # Main mechanism: use the prior-year same-week value
            prediction = float(df["admissions"].loc[min_diff_idx])
        else:
            # Fallback: median of last min(12, n) observations
            k = min(12, n)
            prediction = float(df["admissions"].iloc[-k:].median())

    # Final safety: ensure finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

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
