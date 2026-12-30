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

sample_id: n016. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n007-d000", "hypothesis": "At the 14-day short-lag origins, the target week is in the same seasonal phase as its 52-week-prior week. Adjusting that prior-year target by the ratio of the latest observed week to its 52-week-prior anchor captures interannual level shifts while avoiding least-squares trend overshoot; expect lower MAE on the 28 short-lag origins when recent level differs from the prior year.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse date. target=pd.Timestamp(task['target_end_date']); cutoff=min(pd.Timestamp(task['issue_date']), target) if 'issue_date' in task else target. Keep rows with date <= cutoff, sort by date. If n==0, prediction=0. Otherwise last_date,last_val; lag_days=(target-last_date).days. Define closest(d): nearest history date to d within 14 calendar days, tie choose earliest, return admissions or None. If lag_days<=28: prior_target_val=closest(target-pd.Timedelta(weeks=52)); prior_anchor_val=closest(last_date-pd.Timedelta(weeks=52)); if prior_target_val is not None: if prior_anchor_val is not None and prior_anchor_val>0: prediction=prior_target_val*last_val/prior_anchor_val else prediction=prior_target_val; else prediction=median of last min(12,n) admissions. If lag_days>28: prior_target_val=closest(target-pd.Timedelta(weeks=52)); prediction=prior_target_val if prior_target_val is not None else median of last min(12,n) admissions. If prediction is nonfinite or <0, set 0. Write ./working/prediction.json as {\"prediction\": prediction}.", "rationale": "The parent fits a 6-week linear trend for target_lag_days<=28 and discards prior-year anchors, while fixed short_lag supplies exact 52-week matches: target 2024-11-23 to 2023-11-25=534 and last 2024-11-09 to 2023-11-11=427.", "title": "52-week seasonal-ratio short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "lag=14 enters short branch; 52-week prior target=2023-11-25 (534), prior anchor=2023-11-11 (427), last=182, so prediction=534*182/427, about 227.6."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 557.2943475572047. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Ratio-adjusted seasonal forecast for weekly Texas influenza hospital admissions.

Mechanism:
- Short-lag (target within 28 days of last observation): Fit a least-squares
  linear trend to the last 6 weekly observations and extrapolate to the target
  week using the calendar-aligned horizon.
- Long-lag (target more than 28 days beyond last observation): Use a ratio-
  adjusted seasonal forecast. The prior-year target-period value is adjusted
  by the ratio of the most recent observation to its own prior-year equivalent,
  capturing inter-annual level shifts. This is particularly beneficial for
  long-lag origins (161-203 days ahead) where the current season may deviate
  significantly from the prior year.

Fallbacks:
- If prior_last_val is 0 or not found within 14 days: use prior_target_val directly.
- If prior_target_val not found within 14 days: use median of last min(12, n) observations.

Control check (n007):
- last_date=2024-04-27, last_val=150, target_end_date=2024-11-16, lag=203d
- prior_year_last = 2024-04-27 - 365d = 2023-04-28; closest obs 2023-04-29 (1d) → 110
- prior_year_target = 2024-11-16 - 365d = 2023-11-17; closest obs 2023-11-18 (1d) → 373
- ratio = 150/110 ≈ 1.3636; forecast = 1.3636 * 373 ≈ 508.6
"""

import json
import os

import numpy as np
import pandas as pd


def find_closest_obs(df, target_date, max_days=14):
    """Find the closest observation to target_date within max_days.
    Returns the admissions value (float) or None if no observation within range."""
    date_diffs = (df["date"] - target_date).abs()
    min_diff_idx = date_diffs.idxmin()
    min_diff_days = int(date_diffs.loc[min_diff_idx].days)
    if min_diff_days <= max_days:
        return float(df["admissions"].loc[min_diff_idx])
    return None


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Only use observations up to target_end_date
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_date).days

        if n >= 6 and target_lag_days <= 28:
            # Short-lag: 6-week linear trend extrapolation
            last6 = df["admissions"].iloc[-6:].values.astype(float)
            t = np.arange(6, dtype=float)

            t_mean = t.mean()
            y_mean = last6.mean()
            ss_tt = np.sum((t - t_mean) ** 2)
            ss_ty = np.sum((t - t_mean) * (last6 - y_mean))

            if ss_tt == 0:
                prediction = max(0.0, float(y_mean))
            else:
                b = ss_ty / ss_tt
                a = y_mean - b * t_mean

                h = max(1, round(target_lag_days / 7))
                forecast = a + b * (5 + h)

                if not np.isfinite(forecast) or forecast < 0:
                    last_fit = a + b * 5
                    forecast = max(0.0, last_fit)

                prediction = max(0.0, float(forecast))
        else:
            # Long-lag or insufficient data: ratio-adjusted seasonal forecast
            # Step 1: Find prior-year target value
            prior_year_target = target_end_date - pd.Timedelta(days=365)
            prior_target_val = find_closest_obs(df, prior_year_target, max_days=14)

            # Step 2: Find prior-year last observation value
            prior_year_last = last_date - pd.Timedelta(days=365)
            prior_last_val = find_closest_obs(df, prior_year_last, max_days=14)

            # Step 3: Apply ratio adjustment or fallbacks
            if prior_target_val is not None:
                if prior_last_val is not None and prior_last_val > 0:
                    ratio = last_val / prior_last_val
                    prediction = ratio * prior_target_val
                else:
                    # Fallback A: prior_last_val is 0 or not found
                    prediction = prior_target_val
            else:
                # Fallback B: prior_target_val not found within 14 days
                k = min(12, n)
                prediction = float(df["admissions"].iloc[-k:].median())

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
