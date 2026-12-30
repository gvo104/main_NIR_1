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

sample_id: n062. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n030-d000", "hypothesis": "The season-to-season level shift estimated from recent observations (even from a different season) should apply to the target season. When the current season is running above or below the prior year, the prior-year same-week anchor S should be scaled by the same ratio used in the short-lag branch. Expected effect: improved accuracy on the 7 long-lag origins (161-203 day gaps) where the parent currently uses unadjusted S.", "implementation_instructions": "1. Read task.json and history.csv as in the parent. Filter to date <= issue_date. 2. Compute S (seasonal anchor) exactly as in the parent: closest observation to (target_end_date - 365 days) within 14 days; fallback to median of last min(12,n) observations. 3. For ALL origins (remove the lag_days <= 42 condition), compute ratios from the last min(4, n) observations: for each recent observation (d, v), find the closest observation to (d - 365 days) within 14 days; if found with prior value p > 0, compute r = v/p. 4. If at least 2 valid ratios exist: r0 = median(ratios), R = 1 + 0.6*(r0 - 1), clip R to [0.25, 4]. Prediction = S * R. 5. If fewer than 2 valid ratios: Prediction = S. 6. Fallback: if n == 0, prediction = 0.0. Ensure finite and nonnegative before writing.", "rationale": "The parent's long-lag branch (gap > 42 days) simply returns S (seasonal naive) without any ratio adjustment, despite having recent observations whose prior-year equivalents are available in history. In the long_lag case, the last observation 2024-04-27 (150) has a prior-year equivalent 2023-04-29 (110), giving a ratio of ~1.36, indicating the 2024 season is running ~36% higher than 2023. This information is currently discarded.", "title": "Extend seasonal ratio to long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2023-04-29"], "expected": "Prediction should exceed 373 (the seasonal anchor S from 2023-11-18) because the ratio of 2024-04-27 (150) to its prior-year equivalent 2023-04-29 (110) is approximately 1.36 > 1, so R > 1 and S*R > S = 373."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 375.78105444528353. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Robust short-lag seasonal ratio forecast for weekly Texas influenza hospital admissions.

Mechanism:
1. Compute S (seasonal anchor): the observation closest to (target_end_date - 365 days)
   within 14 days, tie-breaking to the earlier date. If none found, S = median of
   the last min(12, n) observations.
2. If the gap between the last observation and target_end_date is <= 42 days
   (short-lag case), compute a robust ratio R from the last min(4, n) observations
   and their prior-year equivalents:
   - For each recent observation (d, v), find the closest observation to (d - 365 days)
     within 14 days. If found with prior value p > 0, compute r = v/p.
   - If at least 2 valid ratios exist: r0 = median(r), R = 1 + 0.6*(r0 - 1),
     clip R to [0.25, 4]. Prediction = S * R.
   - Otherwise, prediction = S.
3. If the gap is > 42 days (long-lag case), prediction = S (seasonal naive).

Deviation from parent: Instead of using the mean ratio (mean_current / mean_prior),
this uses the median of individual ratios shrunk toward 1 with a shrinkage factor
of 0.6 and clipped to [0.25, 4]. This is more robust to isolated high or zero weeks
that can distort the mean ratio, reducing short-lag MAE when weekly admissions are noisy.
"""

import json
import math
import os

import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to observations available by issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Step 1: Compute S (seasonal anchor)
        prior_year_target = target_end_date - pd.Timedelta(days=365)

        date_diffs = (df["date"] - prior_year_target).abs()
        min_diff = date_diffs.min()
        min_diff_days = int(min_diff.days)

        if min_diff_days <= 14:
            # Find all observations at minimum distance, tie-break to earlier date
            candidates = df[date_diffs == min_diff]
            S = float(candidates.sort_values("date").iloc[0]["admissions"])
        else:
            # Fallback: median of last min(12, n) observations
            k = min(12, n)
            S = float(df["admissions"].iloc[-k:].median())

        # Step 2: Compute lag_days
        last_obs_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_obs_date).days

        # Step 3: If lag_days <= 42, compute robust shrunk median ratio
        if lag_days <= 42:
            # Take the last min(4, n) observations
            k = min(4, n)
            recent = df.iloc[-k:]

            ratios = []

            for _, row in recent.iterrows():
                obs_date = row["date"]
                obs_value = float(row["admissions"])

                # Find closest observation to (obs_date - 365 days) within 14 days
                py_date = obs_date - pd.Timedelta(days=365)
                diffs = (df["date"] - py_date).abs()
                min_d = diffs.min()
                min_d_days = int(min_d.days)

                if min_d_days <= 14:
                    candidates = df[diffs == min_d]
                    prior_val = float(
                        candidates.sort_values("date").iloc[0]["admissions"]
                    )
                    if prior_val > 0:
                        ratios.append(obs_value / prior_val)

            # If at least 2 valid ratios exist, compute shrunk median ratio
            if len(ratios) >= 2:
                r0 = float(pd.Series(ratios).median())
                R = 1.0 + 0.6 * (r0 - 1.0)
                R = max(0.25, min(4.0, R))
                prediction = S * R
            else:
                prediction = S
        else:
            # Long-lag case: use S (seasonal naive)
            prediction = S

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
