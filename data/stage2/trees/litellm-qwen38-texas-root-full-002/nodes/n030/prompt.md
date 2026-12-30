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

sample_id: n030. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n014-d000", "hypothesis": "For the 28 origins with a 14-day lag, the parent's mean ratio of the last four weeks to their prior-year equivalents can be distorted by isolated high or zero weeks. A clipped median ratio, shrunk toward 1, preserves the useful season-to-season level shift but lowers variance, expected to reduce short-lag MAE when weekly admissions are noisy.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, sort by date, keep rows with date <= issue_date. If n=0, write 0. Compute S as the observation closest to target_end_date - 365 days if within 14 days; tie-break earlier date; if none, S=median of the last min(12,n) values. If (target_end_date - last_date).days <= 42, take the last min(4,n) rows. For each row (d,v), find the closest observation to d - 365 days within 14 days; if found with prior value p > 0, add r = v/p. If at least 2 valid r values exist, set r0=median(r), R=1+0.6*(r0-1), clip R to [0.25,4], and prediction=S*R; otherwise prediction=S. If lag > 42, prediction=S. Clamp the final value to finite and nonnegative.", "rationale": "short_lag recent rows show 2024-10-05=2, 2024-11-02=95, and 2024-11-09=182, so the mean current level is sensitive to one large week, which the parent uses directly.", "title": "Robust short-lag seasonal ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-02", "2024-11-09", "2023-11-25"], "expected": "target_lag_days=14 takes short-lag branch; S=534 from 2023-11-25; last-4 window includes 2024-11-02=95 and 2024-11-09=182; output is finite nonnegative, with fallback to 534 if fewer than 2 valid ratios."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 428.88331586239445. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Smoothed seasonal ratio forecast for weekly Texas influenza hospital admissions.

Mechanism:
1. Compute the prior-year target date (target_end_date - 365 days) and find the
   closest observation within 14 days; call its value S (seasonal anchor).
2. If the gap between the last observation and target_end_date is <= 42 days
   (short-lag case), compute a smoothed ratio R from the last min(4, n)
   observations and their prior-year equivalents. If at least 2 prior-year
   equivalents are found and R is in [0.1, 10], forecast = S * R.
   Otherwise fall back to S.
3. If the gap is > 42 days (long-lag case), forecast = S (plain seasonal naive).

Rationale: The parent (seasonal naive, MAE 470.77) uses only the prior-year
target value and discards the recent level. When the current season is running
above or below last year, the raw seasonal naive is biased. The ratio of recent
weeks to their prior-year equivalents captures this season-to-season level shift
and corrects the forecast accordingly.

Deviation: None from the stated direction. All steps follow the implementation
instructions exactly.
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

    # Filter to observations available by target_end_date (no future data)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Step 2: Compute prior-year target value S
        prior_year_target = target_end_date - pd.Timedelta(days=365)

        date_diffs = (df["date"] - prior_year_target).abs()
        min_diff_idx = date_diffs.idxmin()
        min_diff_days = int(date_diffs.loc[min_diff_idx].days)

        if min_diff_days <= 14:
            S = float(df["admissions"].loc[min_diff_idx])
        else:
            # Fallback: median of last min(12, n) observations
            k = min(12, n)
            S = float(df["admissions"].iloc[-k:].median())

        # Step 3: Compute lag_days
        last_obs_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_obs_date).days

        # Step 4: If lag_days <= 42, compute smoothed ratio
        if lag_days <= 42:
            # Take the last min(4, n) observations
            k = min(4, n)
            recent = df.iloc[-k:]

            current_values = []
            prior_year_values = []

            for _, row in recent.iterrows():
                obs_date = row["date"]
                obs_value = float(row["admissions"])
                current_values.append(obs_value)

                # Find closest observation to (obs_date - 365 days) within 14 days
                py_date = obs_date - pd.Timedelta(days=365)
                diffs = (df["date"] - py_date).abs()
                idx = diffs.idxmin()
                diff_days = int(diffs.loc[idx].days)

                if diff_days <= 14:
                    prior_year_values.append(float(df["admissions"].loc[idx]))

            # If at least 2 prior-year equivalents found, compute ratio
            if len(prior_year_values) >= 2:
                mean_current = sum(current_values) / len(current_values)
                mean_prior = sum(prior_year_values) / len(prior_year_values)

                if mean_prior > 0:
                    R = mean_current / mean_prior
                    if math.isfinite(R) and 0.1 <= R <= 10.0:
                        prediction = S * R
                    else:
                        prediction = S
                else:
                    prediction = S
            else:
                # Fewer than 2 prior-year equivalents found; fall back to S
                prediction = S
        else:
            # Step 5: If lag_days > 42, use S (seasonal naive)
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
