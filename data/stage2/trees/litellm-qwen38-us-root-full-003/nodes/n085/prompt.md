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

sample_id: n085. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n041-d001", "hypothesis": "Fitting a quadratic (degree-2) polynomial to the ratio series captures acceleration or deceleration in the epidemic trajectory that a linear trend misses. During rapid growth phases (e.g., the short_lag case where weekly admissions roughly double over 4 weeks), the ratio itself is accelerating, and a quadratic extrapolation will project a higher next-week ratio than a linear one. Expected effect: reduces MAE on the 28 short-lag origins during periods of non-linear epidemic growth or decay.", "implementation_instructions": "Modify the short-lag branch (target_lag_days <= 21) in the parent's main() function. Steps: (1) Compute seasonal_mean_target using compute_seasonal_mean(df, target_end_date, first_date) as in the parent. (2) Compute ratios for the last up to 4 weeks exactly as the parent does (obs_t / seasonal_mean_t for t=0..3, collecting only valid ones). (3) Reverse ratios to oldest-to-newest order. Let n = len(ratios). (4) If n >= 3: fit np.polyfit(x, ratios, 2) where x = np.arange(n, dtype=float); extrapolated_ratio = np.polyval(coeffs, n). (5) If n == 2: fit degree-1 (same as parent). (6) If n == 1: use single-ratio fallback (same as parent). (7) If n == 0 or seasonal_mean_target is None/0: fall back to last_obs. (8) forecast = extrapolated_ratio * seasonal_mean_target; clip to max(0, forecast). Required inputs: same as parent (history.csv, task.json). Fallback: quadratic (n>=3) -> linear (n==2) -> single ratio (n==1) -> last_obs. Ensure np.polyfit does not produce NaN (check np.all(np.isfinite(coeffs)); if not, fall back to degree-1).", "rationale": "In the short_lag fixed input, the last 6 observations (287, 261, 548, 1070, 1440, 2516) show clear acceleration. The parent fits a linear trend to the last 4 ratios, which assumes a constant rate of change in the ratio. A quadratic can capture the increasing rate, producing a higher extrapolated ratio and thus a higher forecast that better matches the accelerating trajectory.", "title": "Short-lag quadratic ratio trend", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-11"], "expected": "Enters short-lag branch (lag=14≤21); with ≥3 valid ratios (including 2516/2776≈0.906 at 2024-11-09), fits degree-2 polynomial; extrapolated ratio > linear extrapolation; forecast = extrapolated_ratio * 4387"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6203.506712278893. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Ratio trend extrapolation for short-lag, with seasonal mean for long-lag.

Mechanism:
  1. Compute target_lag_days = (target_end_date - last_obs_date).days.
  2. Short-lag branch (target_lag_days <= 21):
     a. For each of the last up to 4 weeks (t = 0, 1, 2, 3 from last_obs_date),
        compute ratio_t = obs_t / seasonal_mean_t using the same
        compute_seasonal_mean function (multi-year same-calendar-week mean).
        Collect only weeks where the observation exists (within 4 days) and
        seasonal_mean_t is not None and > 0.
     b. If at least 2 valid ratios exist, assign time indices 0, 1, ..., n-1
        (oldest to newest) and fit a linear regression (np.polyfit degree 1).
        Extrapolate to time index n (one step beyond the last observed ratio).
        forecast = extrapolated_ratio * seasonal_mean_target.
     c. If fewer than 2 valid ratios, fall back to the parent's single-ratio
        method (last_obs / seasonal_mean_last * seasonal_mean_target).
     d. If seasonal_mean_target is None or 0, fall back to last_obs.
     e. Clip to max(0, forecast).
  3. Long-lag branch (target_lag_days > 21):
     - Multi-year seasonal mean anchored at target_end_date (unchanged from parent).
     - Fallback: 1 match use it; 0 matches use median of history.
  4. Ensure forecast is finite and nonnegative.

Applicability:
  The ratio of each observation to its same-calendar-week historical mean
  captures the epidemic's relative intensity. During growth or decline, this
  ratio follows a trend. Extrapolating the ratio trend (fitted over the last
  2-4 weeks) to the target week captures acceleration that a single-point ratio
  misses, improving forecasts when the epidemic trajectory is non-stationary.

Control trace (target_lag_days=14, short-lag branch):
  last_obs_date=2024-11-09, last_obs=2516, target_end_date=2024-11-23
  Ratios computed for weeks 2024-10-19, 2024-10-26, 2024-11-02, 2024-11-09.
  Linear trend fitted over these ratios, extrapolated one step forward.
  forecast = extrapolated_ratio * seasonal_mean_target (≈ 4387 from 2023-11-25).
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def compute_seasonal_mean(df, anchor_date, first_date):
    """
    Compute mean of observations within 4 days of (anchor_date - 364*k) for k=1,2,...
    Returns None if no matches found.
    """
    matches = []
    k = 1
    while True:
        anchor = anchor_date - timedelta(days=364 * k)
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

    if len(matches) == 0:
        return None
    return float(np.mean(matches))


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
        last_obs = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_obs_date).days
        first_date = df["date"].iloc[0]

        if target_lag_days <= 21:
            # Short-lag branch: ratio trend extrapolation
            seasonal_mean_target = compute_seasonal_mean(
                df, target_end_date, first_date
            )

            if seasonal_mean_target is not None and seasonal_mean_target > 0:
                # Compute ratios for the last up to 4 weeks
                ratios = []
                for t in range(4):
                    obs_date = last_obs_date - timedelta(days=7 * t)
                    obs_ts = pd.Timestamp(obs_date)

                    # Find observation closest to obs_date
                    diffs = (df["date"] - obs_ts).abs()
                    closest_idx = diffs.idxmin()
                    diff_days = diffs.iloc[closest_idx].days

                    if diff_days > 4:
                        continue

                    obs_val = float(df["admissions"].iloc[closest_idx])

                    # Compute seasonal mean for this date
                    sm = compute_seasonal_mean(df, obs_date, first_date)

                    if sm is not None and sm > 0:
                        ratio = obs_val / sm
                        ratios.append(ratio)

                # ratios is ordered from newest (t=0) to oldest (t=3)
                # Reverse to get oldest to newest for time indices 0, 1, ..., n-1
                ratios = ratios[::-1]
                n = len(ratios)

                if n >= 2:
                    # Fit linear trend and extrapolate one step forward
                    x = np.arange(n, dtype=float)
                    coeffs = np.polyfit(x, np.array(ratios, dtype=float), 1)
                    extrapolated_ratio = float(np.polyval(coeffs, n))
                    forecast = extrapolated_ratio * seasonal_mean_target
                else:
                    # Fall back to single-ratio method
                    seasonal_mean_last = compute_seasonal_mean(
                        df, last_obs_date, first_date
                    )
                    if seasonal_mean_last is not None and seasonal_mean_last > 0:
                        ratio = last_obs / seasonal_mean_last
                        forecast = ratio * seasonal_mean_target
                    else:
                        forecast = last_obs
            else:
                # seasonal_mean_target is None or 0, fall back to last_obs
                forecast = last_obs

            forecast = max(0.0, forecast)
        else:
            # Long-lag branch: multi-year seasonal mean (parent algorithm)
            matches = []
            k = 1
            while True:
                anchor = target_end_date - timedelta(days=364 * k)
                anchor_ts = pd.Timestamp(anchor)

                if anchor_ts < first_date:
                    break

                diffs = (df["date"] - anchor_ts).abs()
                closest_idx = diffs.idxmin()
                diff_days = diffs.iloc[closest_idx].days

                if diff_days <= 4:
                    matches.append(float(df["admissions"].iloc[closest_idx]))

                k += 1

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
