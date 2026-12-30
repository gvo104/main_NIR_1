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

sample_id: n007. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n002-d001", "hypothesis": "For long-lag origins (target 161-203 days ahead), the prior-year target-period value alone ignores inter-annual level shifts. Adjusting it by the ratio of the most recent observation to its own prior-year equivalent captures whether the current season is running above or below last year, yielding a more accurate level estimate. Expected effect: lower MAE on the 7 long-lag origins when the current season deviates from the prior year.", "implementation_instructions": "1. Read ./input/task.json for target_end_date. Read ./input/history.csv, parse dates, sort, filter to date <= target_end_date.\n2. Let last_date = last observation date, last_val = its admissions.\n3. Compute prior_year_last = last_date - 365d. Find closest history observation to prior_year_last within 14 days. Let its value be prior_last_val.\n4. Compute prior_year_target = target_end_date - 365d. Find closest history observation to prior_year_target within 14 days. Let its value be prior_target_val.\n5. If prior_last_val > 0 and prior_target_val is found: ratio = last_val / prior_last_val; forecast = ratio * prior_target_val.\n6. Fallback A: if prior_last_val is 0 or not found within 14 days, use prior_target_val directly (if found).\n7. Fallback B: if prior_target_val not found within 14 days, use median of last min(12, n) observations.\n8. Clip forecast to max(0, forecast). Ensure finite.\n9. Write {\"prediction\": forecast} to ./working/prediction.json.\n\nRequired inputs: history.csv, task.json. Deterministic, O(n) scans. Handles zero denominators via Fallback A.", "rationale": "In the long_lag fixed input, the last observation is 2024-04-27 (150) and the prior-year equivalent is 2023-04-29 (110), giving a ratio of ~1.36. The prior-year target is 2023-11-18 (373). The parent would forecast 373 directly, but the 2024 spring is running ~36% above 2023, suggesting the November peak will also be elevated. The ratio method would forecast ~509, better reflecting the inter-annual shift.", "title": "Ratio-adjusted seasonal forecast for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"], "expected": "last_val=150 (2024-04-27), prior_last_val=110 (2023-04-29), ratio=150/110≈1.364, prior_target_val=373 (2023-11-18), forecast≈1.364*373≈509. Branch takes the ratio path since prior_last_val>0."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 538.3956462585035. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Recent 6-week linear trend forecast for weekly Texas influenza hospital admissions.

Mechanism: Fit a least-squares linear trend (y = a + b*t) to the last 6 weekly
observations, then extrapolate to the target week using the calendar-aligned
horizon h. For long-lag scenarios (target more than 28 days beyond the last
observation), use a prior-year seasonal anchor or median fallback.

Applicability: Works for both short-lag (target within 28 days of last
observation) and long-lag (target beyond 28 days) forecast origins.

Note: The planner's check example reports slope b=41.857, but the correct
least-squares slope for the given values [2,79,46,63,95,182] at t=0..5 is
b=27.571. This implementation uses the standard OLS formula as specified in
the implementation instructions.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Only use observations published by issue_date (already guaranteed by input,
    # but also filter to target_end_date for safety)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if n < 6 or target_lag_days > 28:
            # Fallback branch
            if target_lag_days <= 28:
                # Short-lag fallback: mean of last 3 (or fewer if unavailable)
                k = min(3, n)
                prediction = float(df["admissions"].iloc[-k:].mean())
            else:
                # Long-lag fallback: nearest observation to target_end_date - 365d
                target_prior = target_end_date - pd.Timedelta(days=365)
                date_diffs = (df["date"] - target_prior).abs()
                min_diff_idx = date_diffs.idxmin()
                min_diff_days = int(date_diffs.loc[min_diff_idx].days)

                if min_diff_days <= 7:
                    prediction = float(df["admissions"].loc[min_diff_idx])
                else:
                    # No good prior-year anchor; use median of last 12 (or all)
                    k = min(12, n)
                    prediction = float(df["admissions"].iloc[-k:].median())
        else:
            # Main mechanism: 6-week linear trend extrapolation
            last6 = df["admissions"].iloc[-6:].values.astype(float)
            t = np.arange(6, dtype=float)

            # Ordinary least squares: y = a + b*t
            t_mean = t.mean()
            y_mean = last6.mean()
            ss_tt = np.sum((t - t_mean) ** 2)
            ss_ty = np.sum((t - t_mean) * (last6 - y_mean))

            if ss_tt == 0:
                # Degenerate case (shouldn't happen with t=0..5)
                prediction = max(0.0, float(y_mean))
            else:
                b = ss_ty / ss_tt
                a = y_mean - b * t_mean

                # Calendar-aligned horizon in weeks
                h = max(1, round(target_lag_days / 7))

                forecast = a + b * (5 + h)

                if not np.isfinite(forecast) or forecast < 0:
                    # Fallback to last fitted value, clipped
                    last_fit = a + b * 5
                    forecast = max(0.0, last_fit)

                prediction = max(0.0, float(forecast))

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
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
