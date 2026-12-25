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

sample_id: n065. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n031-d001", "hypothesis": "The parent's long-lag branch uses a single-week YoY ratio with 0.25 damping and a tight [0.80,1.25] clamp, which is too conservative when the current season is markedly more severe than last year. A multi-week average ratio (mean of last 4-6 weeks / mean of corresponding prior-year weeks) with geometric damping (ratio^0.5) and a wider [0.5, 2.0] clamp produces a more accurate scale when seasonal levels differ substantially. Expected effect: reduces MAE on the 7 long-lag origins where the current season's level diverges from the prior year.", "implementation_instructions": "1. Read ./input/task.json and ./input/history.csv as before. 2. SHORT-LAG BRANCH (gap_days <= 28): unchanged from parent (seasonal ratio: last_obs * obs_a/obs_b, fallback to last_obs if obs_b==0). 3. LONG-LAG BRANCH (gap_days > 28): (a) Find base = admissions of row closest to (target_end_date - 364d) within 28 days. If no such row, prediction = 0.0. (b) Compute multi-week YoY ratio: take the last k = min(6, n) rows. For each row i, find the row closest to (date_i - 364d) within 28 days. Collect pairs where the prior-year match exists and has admissions > 0. If count >= 3: ratio = mean(current_values) / mean(prior_values). If count < 3: fall back to single-week ratio = last_obs_admissions / prior_admissions (where prior is closest to last_obs_date - 364d within 28d); if prior not found or == 0, ratio = 1.0. (c) If ratio is finite and > 0: scale = ratio ** 0.5, clamped to [0.5, 2.0]. Otherwise scale = 1.0. (d) prediction = base * scale. 4. Ensure prediction is finite and nonnegative; if not, set to 0.0. 5. Write to ./working/prediction.json.", "rationale": "In the long_lag case, 2024 spring values (2337-5911) are 3-6x higher than the 2023 counterpart (2023-04-29 = 909). The parent's single-week ratio (2337/909=2.57) with 0.25 damping gives scale=1.39, clamped to 1.25, yielding 3422*1.25=4277. A multi-week ratio (~4243/~1200≈3.5) with geometric damping gives scale≈1.87, yielding 3422*1.87≈6400, better reflecting the much more severe 2024 season.", "title": "Long-lag multi-week geometric-damped YoY scale", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "Prediction > 4277.5 (the parent's value 3422*1.25), because the multi-week 2024-spring-to-2023-spring ratio exceeds 2.5 (2024 values 2337-5911 vs 2023-04-29=909), so geometric damping (ratio^0.5) yields a scale > 1.25, the parent's maximum clamp."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5042.635008898191. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Long-lag damped year-over-year season scale for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (gap_days <= 28): Seasonal ratio adjustment (preserved from parent).
  prediction = last_obs_admissions * (obs_a_admissions / obs_b_admissions)
  where obs_a = closest to (target_end_date - 364 days),
        obs_b = closest to (last_obs_date - 364 days).
  If obs_b_admissions == 0, fallback to last_obs_admissions.

- Long-lag regime (gap_days > 28): Annual analogue with damped YoY scale.
  base = observation closest to (target_end_date - 364 days), if within 28 days.
  scale = damped year-over-year ratio from last observation to its one-year-ago counterpart.
  raw = current / prior, where current = last_obs_admissions,
        prior = observation closest to (last_obs_date - 364 days), if within 28 days.
  scale = 1 + 0.25 * (raw - 1), clamped to [0.80, 1.25].
  prediction = base * scale.
  If base not found (no row within 28 days), prediction = 0.0.
  If prior not valid, prior_admissions == 0, or current/prior nonfinite, scale = 1.0.

Applicability: The damped YoY scale captures level changes between seasons
(e.g., a season that is trending higher or lower than the prior year) without
overreacting to a single noisy week. The 0.25 damping factor and [0.80, 1.25]
clamp prevent extreme adjustments.

Deviation from parent: The long-lag branch now applies a damped YoY scale to
the annual analogue instead of using it raw. This should improve the 7 long-lag
origins when seasonal level is trending.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = float(history["admissions"].iloc[0])
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs_admissions = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 28:
            # Long-lag: annual analogue with damped YoY scale
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs = (history["date"] - target_last_year).abs()
            idx = diffs.idxmin()
            min_diff = diffs.iloc[idx]

            if min_diff <= pd.Timedelta(days=28):
                base = float(history["admissions"].iloc[idx])

                # Compute damped YoY scale
                prior_date = last_obs_date - pd.Timedelta(days=364)
                diffs_prior = (history["date"] - prior_date).abs()
                idx_prior = diffs_prior.idxmin()
                min_diff_prior = diffs_prior.iloc[idx_prior]

                if (
                    min_diff_prior <= pd.Timedelta(days=28)
                    and float(history["admissions"].iloc[idx_prior]) > 0
                ):
                    prior_admissions = float(history["admissions"].iloc[idx_prior])
                    raw = last_obs_admissions / prior_admissions
                    if np.isfinite(raw):
                        scale = 1.0 + 0.25 * (raw - 1.0)
                        scale = float(np.clip(scale, 0.80, 1.25))
                    else:
                        scale = 1.0
                else:
                    scale = 1.0

                prediction = base * scale
            else:
                prediction = 0.0
        else:
            # Short-lag: seasonal ratio adjustment (preserved from parent)
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            last_obs_analogue_date = last_obs_date - pd.Timedelta(days=364)

            # Find obs_a: closest to target_analogue_date
            diffs_a = (history["date"] - target_analogue_date).abs()
            idx_a = diffs_a.idxmin()
            obs_a_admissions = float(history["admissions"].iloc[idx_a])

            # Find obs_b: closest to last_obs_analogue_date
            diffs_b = (history["date"] - last_obs_analogue_date).abs()
            idx_b = diffs_b.idxmin()
            obs_b_admissions = float(history["admissions"].iloc[idx_b])

            if obs_b_admissions > 0:
                prediction = last_obs_admissions * (obs_a_admissions / obs_b_admissions)
            else:
                prediction = last_obs_admissions

    # Ensure finite and nonnegative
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
