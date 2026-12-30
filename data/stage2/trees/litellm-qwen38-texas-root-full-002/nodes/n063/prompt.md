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

sample_id: n063. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n030-d001", "hypothesis": "For a 14-day-ahead forecast, the two most recent ratios (last 2 weeks vs. their prior-year equivalents) best capture the current season-to-season dynamics at the target week. Using their geometric mean instead of the median of 4 ratios makes the estimate more responsive to recent acceleration or deceleration while remaining stable. Expected effect: reduced MAE on the 28 short-lag origins when the season is evolving (accelerating or decelerating) relative to the prior year.", "implementation_instructions": "1. Read task.json and history.csv as in the parent. Filter to date <= issue_date. 2. Compute S (seasonal anchor) exactly as in the parent. 3. Compute lag_days = (target_end_date - last_obs_date).days. 4. If lag_days <= 42 (short-lag): take the last min(4, n) observations. For each, find the closest observation to (obs_date - 365 days) within 14 days; if found with prior value p > 0, compute r = v/p. Collect valid ratios in chronological order. If at least 2 valid ratios exist: take the last 2 (most recent) valid ratios, compute r0 = sqrt(r_{n-1} * r_n) (geometric mean of the two most recent). R = 1 + 0.6*(r0 - 1), clip R to [0.25, 4]. Prediction = S * R. If only 1 valid ratio: R = 1 + 0.6*(r - 1), clip to [0.25, 4], Prediction = S * R. If 0 valid ratios: Prediction = S. 5. If lag_days > 42 (long-lag): same as Direction 1 (compute ratio from last min(4,n) observations, apply shrunk median to S; fallback to S). 6. Ensure finite and nonnegative.", "rationale": "In the short_lag case, admissions are accelerating sharply (63 -> 95 -> 182 over the last 3 weeks). The parent's median of 4 ratios includes observations from 3-4 weeks ago that may reflect different dynamics. The last ratio (182/427 ≈ 0.43) directly estimates the current season's level relative to last year at the same point, and is most relevant to the target week 14 days ahead.", "title": "Geometric mean of last 2 ratios for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-11"], "expected": "The prediction equals S * R where S = 534 (from 2023-11-25) and R is computed from the geometric mean of the last 2 valid ratios. Since the most recent ratio is 182/427 ≈ 0.43 (well below 1), R < 1 and the prediction should be substantially below 534, in the range [133, 400]."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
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
