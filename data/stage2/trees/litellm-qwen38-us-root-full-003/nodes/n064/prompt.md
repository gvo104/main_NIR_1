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

sample_id: n064. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n031-d000", "hypothesis": "The seasonal ratio captures the seasonal shape but assumes the current season follows last year's trajectory exactly. When the current season is accelerating (as in the short_lag case where admissions rise from 287 to 2516 over 6 weeks), the ratio under-predicts. Adding a damped linear trend increment (slope × gap_weeks × 0.5) corrects for the trajectory divergence. Expected effect: reduces MAE on short-lag origins where the current season trends away from last year's shape.", "implementation_instructions": "1. Read ./input/task.json for target_end_date and ./input/history.csv. Parse dates, sort by date. 2. Compute gap_days = (target_end_date - last_obs_date).days. 3. SHORT-LAG BRANCH (gap_days <= 28): (a) Compute seasonal ratio prediction as in parent: find obs_a = row closest to (target_end_date - 364d) within 28d, obs_b = row closest to (last_obs_date - 364d) within 28d. seasonal_pred = last_obs_admissions * (obs_a_admissions / obs_b_admissions). If obs_b_admissions == 0, seasonal_pred = last_obs_admissions. (b) Compute trend correction: take the last min(6, n) rows. If n >= 3, fit OLS linear regression of admissions on week-index (0,1,2,...). slope = OLS slope. gap_weeks = gap_days / 7.0. trend_correction = slope * gap_weeks * 0.5. If n < 3 or slope is non-finite, trend_correction = 0. (c) prediction = seasonal_pred + trend_correction. 4. LONG-LAG BRANCH (gap_days > 28): unchanged from parent (annual analogue with damped YoY scale, clamp [0.80,1.25]). 5. Ensure prediction is finite and nonnegative; if not, set to 0.0. 6. Write to ./working/prediction.json.", "rationale": "In the short_lag case, recent admissions rise monotonically (287→261→548→1070→1440→2516), indicating strong acceleration. The parent's pure seasonal ratio (2516×4387/2776≈3975) assumes last year's week-over-week growth rate applies, but the current trajectory is steeper. A trend correction of ~434 (slope≈434/wk × 2 wks × 0.5 damping) brings the prediction to ~4410, better reflecting the accelerating season.", "title": "Short-lag trend-corrected seasonal ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Prediction > 3975 (the parent's pure seasonal ratio value 2516*4387/2776), because the 6-week OLS slope is strongly positive (~434/wk) and the damped trend increment over 2 gap weeks is positive, adding ~434 to the seasonal ratio base."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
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
