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

sample_id: n078. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n038-d000", "hypothesis": "Adding the same-week-last-year value as a third equal-weight component anchors the forecast to the seasonal level, preventing under-prediction during rapid seasonal onset (e.g., fall acceleration). Expected to reduce MAE on short-lag origins where the 6-week trend captures an accelerating arc that the seasonal anchor corrects.", "implementation_instructions": "1. Read task.json and history.csv as in parent. 2. Compute target_lag_days = (target_end_date - last_obs_date).days. 3. Short-lag branch (target_lag_days <= 21): (a) Fit 6-week linear trend as in parent, compute trend_pred by extrapolating to x_future = target_lag_days/7. (b) Find seasonal_anchor: anchor_ts = target_end_date - 364 days; find the observation in history closest to anchor_ts; if within 7 days, use its admissions value as seasonal_anchor; if no observation within 7 days, set seasonal_anchor = None. (c) If seasonal_anchor is not None: forecast = (trend_pred + last_obs + seasonal_anchor) / 3.0. (d) If seasonal_anchor is None (fallback): forecast = 0.5 * trend_pred + 0.5 * last_obs. (e) Clip to max(0, forecast). 4. Long-lag branch: unchanged from parent (multi-year seasonal mean). 5. Fallback for < 3 observations: use last_obs. 6. Ensure finite and nonnegative, write to prediction.json.", "rationale": "The short_lag case shows admissions accelerating from 287 to 2516 over five weeks, while the same-week-last-year value (2023-11-25, admissions=4387) is available in history but entirely discarded by the parent. The parent's R²-adaptive blend yields ~2815, well below the seasonal anchor, suggesting systematic under-prediction during fall onset.", "title": "Trend-persistence-seasonal three-way blend", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2024-11-09"], "expected": "Forecast exceeds 3000 because the seasonal anchor (4387 at 2023-11-25) pulls the three-way blend above the parent's ~2815 trend-persistence value"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6078.068160433386. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
R²-adaptive trend-persistence blend for short-lag, seasonal mean for long-lag.

Mechanism:
  1. Compute target_lag_days = (target_end_date - last_obs_date).days.
  2. Short-lag branch (target_lag_days <= 21):
     - Take the last min(6, len(df)) observations.
     - Assign x = week offset from last observation: x[i] = i - (n-1),
       so the last observation has x=0 and the oldest of the window has x=-(n-1).
     - Fit y = a + b*x via numpy.polyfit(x, y, 1).
     - Extrapolate to x_future = target_lag_days / 7.0 to get trend_pred.
     - Compute R² = 1 - SS_res/SS_tot of the fit (R²=0 if SS_tot==0).
     - Set w_trend = clip(0.3 + 0.4 * R², 0.3, 0.7), w_persist = 1 - w_trend.
     - forecast = w_trend * trend_pred + w_persist * last_obs.
     - Clip to max(0, forecast).
     - Fallback: if fewer than 3 observations, use last_obs directly.
  3. Long-lag branch (target_lag_days > 21):
     - Multi-year seasonal mean: anchor at target_end_date - 364*k for k=1,2,...
       collect matches within 4 days, average them.
     - Fallback: 1 match use it; 0 matches use median of history.
  4. Ensure forecast is finite and nonnegative.

Applicability:
  The fixed 0.5/0.5 blend over-weights the linear trend when it is noisy
  (low R²) and under-weights it when the trend is strong and consistent.
  Adapting the trend weight as w_trend = 0.3 + 0.4 * R² (clamped to [0.3, 0.7])
  reduces MAE by trusting the trend more when the fit is good and falling back
  toward persistence when it is not. Expected benefit is concentrated on
  short-lag origins where the 6-point window sometimes captures a turning
  point or noisy segment.

Deviation note:
  The parent used a fixed 0.5/0.5 blend. This implementation replaces that
  with an R²-adaptive weight. All other logic (long-lag seasonal mean,
  x-axis convention, clipping) is preserved from the parent.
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
            # Short-lag branch: R²-adaptive trend-persistence blend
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

                # Compute R² of the fit
                y_hat = a + b * x
                y_mean = np.mean(y)
                ss_tot = np.sum((y - y_mean) ** 2)
                ss_res = np.sum((y - y_hat) ** 2)

                if ss_tot == 0:
                    r_squared = 0.0
                else:
                    r_squared = 1.0 - ss_res / ss_tot

                # Adaptive weight: w_trend = clip(0.3 + 0.4 * R², 0.3, 0.7)
                w_trend = np.clip(0.3 + 0.4 * r_squared, 0.3, 0.7)
                w_persist = 1.0 - w_trend

                # Last observed value
                last_obs = float(recent["admissions"].iloc[-1])

                # Adaptive blend
                forecast = w_trend * trend_pred + w_persist * last_obs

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
