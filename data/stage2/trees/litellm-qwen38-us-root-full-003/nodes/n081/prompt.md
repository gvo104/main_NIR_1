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

sample_id: n081. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n039-d001", "hypothesis": "The ratio of last year's target-week value to last year's current-week value captures the typical seasonal evolution shape (convex acceleration or concave deceleration). Scaling the current observation by this ratio projects forward using the actual seasonal curvature rather than assuming constant linear velocity, which should improve accuracy during non-linear seasonal phases.", "implementation_instructions": "In the short-lag branch: (1) Compute last_obs_date and target_lag_days as before. (2) Find the observation closest to (last_obs_date - 364 days) within 4 days; call it prev_current. (3) Find the observation closest to (target_end_date - 364 days) within 4 days; call it prev_target. (4) If both found and prev_current > 0: ratio = prev_target / prev_current; ratio_pred = last_obs * ratio. (5) Compute trend_persistence = 0.5*trend_pred + 0.5*last_obs (same 6-point linear fit as parent). (6) forecast = 0.5*ratio_pred + 0.5*trend_persistence. (7) Fallback: if either prior-year observation is missing (no row within 4 days) or prev_current == 0, set forecast = trend_persistence (no ratio blending). (8) Clip to max(0, forecast). Keep long-lag branch unchanged.", "rationale": "The parent's linear trend assumes constant weekly change, but flu admissions follow a convex-then-concave trajectory. The calendar_rows for short_lag show 2776 (2023-11-11) evolving to 4387 (2023-11-25) over 2 weeks—a 58% increase that a linear fit on raw values cannot replicate without knowing the shape.", "title": "Seasonal ratio projection", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-11", "2023-11-25"], "expected": "ratio = 4387/2776 ≈ 1.580; ratio_pred = 2516*1.580 ≈ 3975; final forecast ≈ 0.5*3975 + 0.5*trend_persistence_blend, which is a verifiable numeric value distinct from the parent's 0.4*blend+0.6*4387."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6098.149714285714. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal anchor blend for short-lag origins.

Mechanism:
  1. Compute target_lag_days = (target_end_date - last_obs_date).days.
  2. Short-lag branch (target_lag_days <= 21):
     a. Compute the parent's trend-persistence blend:
        - Take the last min(6, len(df)) observations.
        - Fit y = a + b*x via numpy.polyfit where x[i] = i - (n-1)
          (last obs has x=0, oldest in window has x=-(n-1)).
        - Extrapolate to x_future = target_lag_days / 7.0 for trend_pred.
        - parent_blend = 0.5 * trend_pred + 0.5 * last_obs.
     b. Compute seasonal anchor: anchor = target_end_date - 364 days.
        Search history for the row with date closest to anchor within 4 days.
     c. If found and its admissions > 0:
        forecast = 0.4 * parent_blend + 0.6 * seasonal_val.
        Otherwise: forecast = parent_blend (unchanged).
     d. Clip to max(0, forecast).
     Fallback: if fewer than 3 observations, use last_obs directly.
  3. Long-lag branch (target_lag_days > 21):
     - Multi-year seasonal mean: anchor at target_end_date - 364*k for k=1,2,...
       collect matches within 4 days, average them.
     - Fallback: 1 match use it; 0 matches use median of history.
  4. Ensure forecast is finite and nonnegative.

Applicability:
  During flu season, the same calendar week from the prior year provides a
  level anchor for where the season typically is at this point. The parent's
  short-lag trend-persistence blend can under-extrapolate a convex
  acceleration phase (early flu season). Blending with the prior-year
  same-week value (weight 0.4 parent / 0.6 seasonal) anchors the forecast
  to the seasonal magnitude, reducing MAE when the season is in a
  growth/acceleration phase.

  For long-lag origins (>21 days), recent observations are too stale, so the
  multi-year seasonal mean is retained as a robust fallback.

Deviation note:
  The seasonal anchor uses exactly 364 days (52 weeks) rather than 365 to
  align to the same day-of-week in the prior year, which is important for
  weekly data. The search tolerance is 4 days to handle minor date
  misalignments.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        forecast = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 21:
            # Short-lag branch: trend-persistence blend + seasonal anchor
            n_points = min(6, len(df))
            recent = df.iloc[-n_points:].reset_index(drop=True)

            if len(recent) < 3:
                # Fallback: use last observation directly
                forecast = float(recent["admissions"].iloc[-1])
            else:
                # x[i] = i - (n_points - 1), so last obs has x=0
                x = np.arange(n_points, dtype=float) - (n_points - 1)
                y = recent["admissions"].values.astype(float)

                # Fit linear: y = a + b*x
                coeffs = np.polyfit(x, y, 1)  # returns [b, a]
                b, a = coeffs[0], coeffs[1]

                # Extrapolate to x_future = target_lag_days / 7.0
                x_future = target_lag_days / 7.0
                trend_pred = a + b * x_future

                # Last observed value
                last_obs = float(recent["admissions"].iloc[-1])

                # Parent's 50/50 blend
                parent_blend = 0.5 * trend_pred + 0.5 * last_obs

                # Seasonal anchor: target_end_date - 364 days
                anchor = target_end_date - timedelta(days=364)
                anchor_ts = pd.Timestamp(anchor)

                # Search for the row closest to anchor within 4 days
                diffs = (df["date"] - anchor_ts).abs()
                closest_idx = diffs.idxmin()
                diff_days = diffs.iloc[closest_idx].days

                if diff_days <= 4:
                    seasonal_val = float(df["admissions"].iloc[closest_idx])
                    if seasonal_val > 0:
                        forecast = 0.4 * parent_blend + 0.6 * seasonal_val
                    else:
                        forecast = parent_blend
                else:
                    # No row within 4 days of anchor: use parent blend unchanged
                    forecast = parent_blend

                forecast = max(0.0, float(forecast))
        else:
            # Long-lag branch: multi-year seasonal mean
            first_date = df["date"].iloc[0]

            matches = []
            k = 1
            while True:
                anchor = target_end_date - timedelta(days=364 * k)
                anchor_ts = pd.Timestamp(anchor)

                # Stop when anchor is before the first available observation
                if anchor_ts < first_date:
                    break

                # Find the observation closest to the anchor
                diffs = (df["date"] - anchor_ts).abs()
                closest_idx = diffs.idxmin()
                diff_days = diffs.iloc[closest_idx].days

                if diff_days <= 4:
                    matches.append(float(df["admissions"].iloc[closest_idx]))

                k += 1

            # Determine forecast based on number of matches
            if len(matches) >= 2:
                forecast = float(np.mean(matches))
            elif len(matches) == 1:
                forecast = float(matches[0])
            else:
                forecast = float(df["admissions"].median())

    # Ensure finite and nonnegative
    forecast = max(0.0, forecast)
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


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
