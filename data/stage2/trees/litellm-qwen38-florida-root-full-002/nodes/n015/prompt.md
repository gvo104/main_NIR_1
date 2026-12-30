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

sample_id: n015. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n006-d001", "hypothesis": "The ratio of the prior-year target-week value to the prior-year value at the last observation's calendar position captures the expected multiplicative seasonal change between the two time points. Multiplying the last observed value by this ratio adapts the current season's level to the target's seasonal position. For short-lag origins the ratio is near 1 (reducing to persistence); for long-lag origins it captures the seasonal amplification from low to peak season. This preserves the current season's relative intensity, which the parent's additive anchor discards.", "implementation_instructions": "1. Read ./input/history.csv and ./input/task.json. Parse dates, coerce admissions to float, sort by date, drop non-finite rows. 2. If history is empty, write prediction=0.0 and exit. 3. Let (last_date, last_value) be the most recent row. 4. Find prior-year target: candidate_t = target_end_date - 365 days; locate the history row minimizing |date - candidate_t| (ties: earlier date). Let its value be v_prior_target. 5. Find prior-year last-obs: candidate_l = last_date - 365 days; locate the history row minimizing |date - candidate_l| (ties: earlier date). Let its value be v_prior_last. 6. If v_prior_last > 0 and v_prior_target is found: ratio = v_prior_target / v_prior_last; clamp ratio to [0.1, 10.0]; prediction = last_value * ratio. 7. Fallback (v_prior_last == 0, or either prior-year row not found): prediction = last_value. 8. Clip to max(0, prediction). Ensure finite; if not, set 0.0. 9. Write {\"prediction\": prediction} to ./working/prediction.json.", "rationale": "The parent's additive seasonal anchor (MAE 667.29) replaces the current observation entirely with a prior-year value, discarding information about the current season's intensity. A multiplicative ratio retains the current season's level while adjusting for the seasonal position shift, offering a different forecast mechanism from both pure persistence and the parent's additive anchor.", "title": "Seasonal ratio: scale last value by prior-year seasonal change", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Last obs 2024-04-27 (266). Prior-year target: 2023-11-18 (652). Prior-year last-obs: 2023-04-29 (137). Ratio = 652/137 ≈ 4.76 (within [0.1,10]). Prediction ≈ 266 × 4.76 ≈ 1265.9."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 667.2857142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Nearest prior-year weekly anchor forecast for weekly Florida influenza hospital admissions.

Mechanism: The forecast is the admissions value from the history date closest to
(target_end_date - 365 days). This exploits the strong annual seasonality in influenza
admissions, making the forecast depend on the target calendar position rather than
the recency of the last observation. This is particularly beneficial for origins
where the last released observation is months stale (long-lag regime, 161-203 days).

Applicability: Most effective when the target falls in a seasonally active period
(October-April for Florida influenza). For short-lag origins, the prior-year value
still provides a strong seasonal anchor aligned to the target week. If no usable
history exists, falls back to 0.

No training, randomness, or network access required. Runtime is trivial.
"""

import json
import os
import math
import pandas as pd


def main():
    # Read input
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    if os.path.exists(history_path):
        df = pd.read_csv(history_path)
    else:
        df = pd.DataFrame(columns=["date", "admissions"])

    # Fallback: if history is empty or missing admissions column, output 0
    if df.empty or "admissions" not in df.columns:
        prediction = 0.0
    else:
        # Parse dates and coerce admissions to float
        df["date"] = pd.to_datetime(df["date"])
        df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

        # Sort by date and drop nonfinite rows
        df = df.sort_values("date").reset_index(drop=True)
        df = df.dropna(subset=["date", "admissions"])
        df = df[df["admissions"].apply(math.isfinite)]

        if df.empty:
            prediction = 0.0
        else:
            # Compute candidate date: target - 365 days
            candidate = target_end_date - pd.Timedelta(days=365)

            # Find the history date minimizing abs(date - candidate)
            # Break ties by earlier date
            distances = (df["date"] - candidate).abs()
            min_dist = distances.min()
            candidates = df[distances == min_dist]
            # Break ties by earlier date (sort and take first)
            best_row = candidates.sort_values("date").iloc[0]
            prediction = float(best_row["admissions"])

            # Clip to nonnegative
            prediction = max(0.0, prediction)

    # Ensure it's finite
    if not math.isfinite(prediction):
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
