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

sample_id: n033. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n015-d001", "hypothesis": "A supervised model can condition on the actual forecast lag, day-of-year, recent rolling levels, and prior-year same-week values, using both 14-day and 161-203-day training examples. Expected effect: better calibration across the 28 short and 7 long origins than a single ratio, especially when season intensity changes; if training examples for the current lag are insufficient, fallback to robust recent median.", "implementation_instructions": "Read task/history; sort. Create ./working. Define H_short=[14] and H_long=list(range(140,211,7)); choose H by current lag bucket (<=28 vs >28). Build samples: for each historical target date t and h in H with at least 14 rows <= t-h, cutoff=t-h and use only rows <= cutoff; y=admissions at t. Features: lag_days=h; last1,last2,median3,median8,median12 of rows <=cutoff (missing replaced by overall median of rows <=cutoff, else 0); day_of_year, week, year of t; prior1=nearest row to t-364 within 14d among rows <=cutoff, missing=0; prior2=nearest to t-728 within 14d, missing=0. These features match the forecast horizon because they use only data available at simulated issue date t-h and encode h. If fewer than 30 samples, add all H; if still <10, skip model. Fit LGBMRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, num_leaves=7, subsample=0.9, colsample_bytree=0.9, random_state=0, n_jobs=1, deterministic=True) or GradientBoostingRegressor if import fails. For target_end_date compute the same features with cutoff=last_date and h=lag_days; prior1=nearest target-364 within 14d. If prediction finite, use max(0,pred); otherwise fallback median of last 3 rows, or 0 if none. Write finite nonnegative prediction to ./working/prediction.json. No ratios are used; zero/missing prior features are safe.", "rationale": "The released origins contain 28 with 14-day lag and 7 with 161-203-day lag, and short_lag/long_lag show different available rows (2024-11-09=142 vs 2024-04-27=151), so a model should explicitly use lag_days and recent features.", "title": "Horizon-matched LightGBM lag-calendar model", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25"], "expected": "history_rows=111 and lag_days=14 select the short-horizon LightGBM branch; the forecast feature vector includes last1=142 from 2024-11-09, lag_days=14, and prior1=459 from 2023-11-25; output is finite and nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 796.9620222780595. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Aggregate seasonal ratio with 12-week window for weekly CA influenza hospital admissions.

Mechanism:
- For short-lag origins (last observation within 28 days of target_end_date):
  1. Find the prior-year target-week value (target_end_date - 364 days, nearest obs within 14 days).
  2. Take up to 12 most recent observations as the "current" window.
  3. For each observation in that window, find its prior-year counterpart (364 days earlier, nearest obs within 14 days).
  4. Collect (current, prior) pairs where prior > 0.
  5. If at least 4 valid pairs: ratio = median(current_values) / median(prior_values), clamped to [0.1, 5.0].
     prediction = prior_year_target_value * ratio.
  6. If fewer than 4 valid pairs: fall back to persistence (last observed value).
- For long-lag origins (>28 days): use nearest prior-year same-week observation (within 7 days); if unavailable, use overall median.
- Fallback for empty history: prediction = 0.

Applicability: Best when the influenza season has a recognizable shape and the current season's
intensity relative to the prior year is a stable ratio. The 12-week median aggregation
reduces variance compared to using individual weekly ratios, providing a more stable
intensity estimate.

Deviation from parent: Instead of computing individual ratios for up to 3 recent weeks and
taking their median, this implementation aggregates the median of current values and the
median of prior values separately over a 12-week window, then computes the ratio from those
two medians. This reduces per-week noise by a factor of roughly sqrt(12) per side.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_obs(df, target_date, max_days=14):
    """Find the observation in df closest to target_date within max_days.
    Returns (value, found) tuple."""
    date_diffs = (df["date"] - target_date).abs()
    min_diff_pos = int(date_diffs.values.argmin())
    min_diff = date_diffs.iloc[min_diff_pos]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df["admissions"].iloc[min_diff_pos]), True
    return None, False


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            # Short-lag: aggregate seasonal ratio with 12-week window
            # Step 1: Find prior-year target
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            target_prior, found_target = find_nearest_obs(
                df, prior_year_target, max_days=14
            )

            if found_target and target_prior is not None:
                # Step 2: Take up to 12 most recent observations
                window_size = min(12, n)
                window = df.iloc[-window_size:]

                # Step 3 & 4: For each obs in window, find prior-year counterpart
                current_values = []
                prior_values = []

                for i in range(window_size):
                    obs_date = window["date"].iloc[i]
                    obs_val = float(window["admissions"].iloc[i])

                    prior_ref = obs_date - pd.Timedelta(days=364)
                    ref_prior, found_ref = find_nearest_obs(df, prior_ref, max_days=14)

                    if found_ref and ref_prior is not None and ref_prior > 0:
                        current_values.append(obs_val)
                        prior_values.append(ref_prior)

                # Step 5: If at least 4 valid pairs, compute aggregate ratio
                if len(current_values) >= 4:
                    med_current = float(np.median(current_values))
                    med_prior = float(np.median(prior_values))
                    ratio = med_current / med_prior
                    ratio = max(0.1, min(5.0, ratio))
                    prediction = target_prior * ratio
                else:
                    # Step 6: Fewer than 4 valid pairs, fall back to persistence
                    prediction = last_value
            else:
                # Prior-year target not found, fall back to persistence
                prediction = last_value
        else:
            # Long lag: use prior-year same-week
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            prior_val, found = find_nearest_obs(df, prior_year_target, max_days=7)

            if found and prior_val is not None:
                prediction = prior_val
            else:
                prediction = float(df["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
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
