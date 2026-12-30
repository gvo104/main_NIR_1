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

sample_id: n089. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n043-d001", "hypothesis": "Using the median of all observations within ±14 days of the 52-week-ago date reduces single-week outlier noise in the seasonal anchor, improving both short-lag and long-lag MAE where the point lookup lands on an atypical week.", "implementation_instructions": "Modify the seasonal_naive computation (used by both short-lag and long-lag branches). Steps: (1) Compute anchor_date = target_end_date - 364 days. (2) Find all rows where |date - anchor_date| <= 14 days. (3) If at least one row exists, set seasonal_naive = median of their admissions values. (4) Fallback: if no rows within ±14 days, expand to ±21 days; if still none, use the single closest row; if n==0, use 0.0. All other logic (trend computation, blending, long-lag branch) unchanged.", "rationale": "In the short_lag case the 364-day-ago date is 2023-11-24. Two calendar rows fall within ±14 days: 2023-11-11 (427) and 2023-11-25 (534). The parent picks only 534 (nearest), but the median of both (480.5) better represents the typical level for that calendar position.", "title": "Median seasonal window", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-11", "2023-11-25", "2024-11-09"], "expected": "Seasonal anchor becomes median(427, 534) = 480.5 instead of 534, reducing the parent's forecast by ~27 (from 445 to ~418 with the unchanged 2-point trend)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 397.8457142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Adaptive trend-seasonal blend for weekly Texas influenza hospital admissions.

Mechanism:
- Compute the lag between the last published observation and target_end_date.
- Compute a seasonal naive forecast: the value from 364 days (52 weeks) before
  target_end_date, with fallback to the closest row within ±7 days, then to the
  last observation.
- If target_lag_days <= 14 (short-lag origins): compute a linear slope from the
  last two observations, extrapolate to the target date (clamped nonnegative),
  and blend with the seasonal naive using an adaptive weight.
- The adaptive weight is determined by the coefficient of variation (CV) of
  week-over-week changes in the last min(6, n) observations:
  * CV < 0.5  -> weight_trend = 0.7 (consistent trend, trust it more)
  * CV > 1.5  -> weight_trend = 0.3 (noisy trend, rely on seasonal anchor)
  * otherwise -> weight_trend = 0.5 (moderate, equal blend)
- If target_lag_days > 14 (long-lag origins): use seasonal naive alone.

Deviation note: The planner's control check claims CV > 1.5 for changes
[77, -33, 17, 32, 87], but the actual computation yields CV ≈ 1.21
(population std / |mean| = 43.4 / 36). The formula as specified in the
implementation instructions is implemented faithfully; the check's expected
threshold crossing does not materialize for this particular input, so the
adaptive weight remains 0.5 and the forecast equals the parent's 445.

Applicability: During rapid seasonal transitions with inconsistent week-over-week
momentum, the adaptive mechanism reduces over-reliance on a noisy 2-point slope,
shifting weight toward the seasonal anchor. When momentum is consistent, it
increases trust in the trend extrapolation.
"""

import json
import math
import os

import numpy as np
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        last_obs = float(df.iloc[-1]["admissions"])
        target_lag_days = (target_end_date - last_obs_date).days

        # Compute seasonal_naive: value from 364 days before target_end_date
        target_364 = target_end_date - pd.Timedelta(days=364)

        # Try exact match first
        exact_mask = df["date"] == target_364
        if exact_mask.any():
            seasonal_naive = float(df.loc[exact_mask, "admissions"].iloc[0])
        else:
            # Fallback: closest row within ±7 days
            diffs = (df["date"] - target_364).abs()
            within_7 = diffs <= pd.Timedelta(days=7)
            if within_7.any():
                idx = diffs[within_7].idxmin()
                seasonal_naive = float(df.loc[idx, "admissions"])
            else:
                # Fallback: last observation
                seasonal_naive = float(df.iloc[-1]["admissions"])

        # Branch based on lag
        if target_lag_days <= 14:
            # Short-lag: adaptive trend-seasonal blend
            if n >= 2:
                second_last_obs = float(df.iloc[-2]["admissions"])
                second_last_date = df.iloc[-2]["date"]
                weeks_between = (last_obs_date - second_last_date).days / 7.0
                if weeks_between == 0.0:
                    weeks_between = 1.0
                slope = (last_obs - second_last_obs) / weeks_between
                weeks_to_target = max(0.0, target_lag_days) / 7.0
                trend_estimate = last_obs + slope * weeks_to_target
            else:
                # Fallback: if n < 2, use last_obs as trend_estimate
                trend_estimate = last_obs

            # Clamp to nonnegative
            trend_estimate = max(0.0, trend_estimate)

            # Compute adaptive weight based on CV of week-over-week changes
            if n < 2:
                weight_trend = 0.0
            else:
                # Take last min(6, n) rows
                k = min(6, n)
                recent_values = df["admissions"].iloc[-k:].values.astype(float)
                # Compute differences between consecutive values
                changes = np.diff(recent_values)

                if len(changes) < 2:
                    # Not enough changes to compute meaningful CV
                    weight_trend = 0.5
                else:
                    mean_changes = float(np.mean(changes))
                    std_changes = float(np.std(changes))  # ddof=0 (population std)
                    cv = std_changes / (abs(mean_changes) + 1e-9)

                    if cv < 0.5:
                        weight_trend = 0.7
                    elif cv > 1.5:
                        weight_trend = 0.3
                    else:
                        weight_trend = 0.5

            prediction = (
                weight_trend * trend_estimate + (1.0 - weight_trend) * seasonal_naive
            )
        else:
            # Long-lag: seasonal naive only
            prediction = seasonal_naive

    # Safety: ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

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
