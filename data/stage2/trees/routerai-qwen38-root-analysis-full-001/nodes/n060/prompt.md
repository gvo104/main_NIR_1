# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n060. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n029-d000", "hypothesis": "The season-intensity ratio computed from winter/spring observations does not generalize to fall targets and adds ~3374 points of average error per long-lag origin versus pure persistence. Reverting the long-lag branch to the last observed value should recover the n000-level MAE of approximately 6333, improving the overall score by roughly 675 points.", "implementation_instructions": "Read task.json and history.csv as in the parent. Compute target_lag_days = (target_end_date - last_date).days. If n_rows == 0, prediction = 0.0. Otherwise, prediction = float(df['admissions'].iloc[-1]) regardless of target_lag_days. This is a single-branch persistence model. No ratio computation, no annual analogue lookup, no clipping needed. Fallback: if n_rows == 0, output 0.0. Ensure prediction is finite and nonnegative before writing to ./working/prediction.json as {\"prediction\": number}.", "rationale": "n000 (pure persistence, MAE 6332.71) outperforms the parent n029 (persistence short + ratio long, MAE 7007.51) by 674.8 points. Since both use identical persistence logic for the 28 short-lag origins, the entire difference comes from the 7 long-lag origins where the ratio scaling introduces large errors. The ratio is computed from the last 12 observations (winter/spring tail) but applied to a fall target, a seasonal mismatch that the data confirms is harmful.", "title": "Replace season-intensity ratio with persistence for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "Prediction equals 2337 (the last observed value on 2024-04-27), not the ratio-scaled annual analogue which the parent would compute as approximately 3422 * ratio."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 7007.5142857142855. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Persistence for short-lag origins with season-intensity ratio scaling for long-lag origins.

Mechanism:
- For short-lag origins (target_lag_days <= 14 and n_rows >= 4): Use persistence,
  i.e., prediction = last observed admissions value. This replaces the parent's
  linear trend extrapolation which was found to add noise relative to the simple
  last-value forecast at 2-week lead times.
- For long-lag origins (target_lag_days > 14) with sufficient history (n_rows >= 55):
  1. Find the annual analogue A (closest observation to target_end_date - 364 days).
  2. Compute season-intensity ratio: for each of the last 12 observations, find
     the observation closest to (date - 364 days). If found within 4 days and
     value > 0, compute ratio = current / prior. Collect all valid ratios.
  3. If at least 3 valid ratios exist: ratio = clip(median(ratios), 0.5, 3.0).
     Prediction = A * ratio.
  4. If fewer than 3 valid ratios: fall back to A (unscaled annual analogue).
- Fallbacks: n_rows == 0 -> 0.0; n_rows < 4 -> last value;
  4 <= n_rows < 55 with long lag -> median.

Applicability: Persistence is a stable predictor when the target is close to the
last observation (short lag). The linear trend fitted to 4-6 noisy weekly points
was found to degrade performance (n000 MAE 6332.71 vs n005 MAE 6353.98). The
long-lag branch retains the season-intensity ratio scaling to handle inter-seasonal
intensity variation.

Deviation from plan: None. The implementation follows the direction exactly.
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

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 14 and n_rows >= 4:
            # Short-lag: persistence (last observed value)
            prediction = float(df["admissions"].iloc[-1])
        elif n_rows < 4:
            # Fallback: too few rows for any meaningful forecast
            prediction = float(df["admissions"].iloc[-1])
        elif n_rows < 55:
            # Long-lag but insufficient history for annual analogue
            prediction = float(df["admissions"].median())
        else:
            # Long-lag with sufficient history: season-intensity ratio scaling
            # Step 1: Find annual analogue A (closest observation to target - 364 days)
            target_minus_52 = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - target_minus_52).abs()
            idx_a = date_diffs.idxmin()
            A = float(df.loc[idx_a, "admissions"])

            # Step 2: Compute season-intensity ratio from last 12 observations
            n_ratio_window = min(12, n_rows)
            recent = df.tail(n_ratio_window)

            ratios = []
            for _, row in recent.iterrows():
                d = row["date"]
                target_prior = d - pd.Timedelta(days=364)
                # Find closest observation to target_prior
                diffs = (df["date"] - target_prior).abs()
                idx_closest = diffs.idxmin()
                min_diff = diffs.min()
                # Require within 4 days to ensure correct week matching
                if min_diff <= pd.Timedelta(days=4):
                    prior_val = float(df.loc[idx_closest, "admissions"])
                    curr_val = float(row["admissions"])
                    if prior_val > 0:
                        ratios.append(curr_val / prior_val)

            # Step 3: Apply ratio scaling
            if len(ratios) >= 3:
                ratio = float(np.clip(np.median(ratios), 0.5, 3.0))
                prediction = A * ratio
            else:
                # Fewer than 3 valid ratios: fall back to unscaled annual analogue
                prediction = A

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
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
