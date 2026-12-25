# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n052. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n025-d000", "hypothesis": "The parent assumes the year-over-year ratio is constant between the last observation and the target. When the ratio itself is trending (e.g., this year's season is accelerating relative to last year), a constant-ratio assumption under-predicts. Extrapolating the trend in the YoY ratio over the last 3-4 weeks to the target date captures this dynamic and should reduce MAE on the 28 short-lag origins.", "implementation_instructions": "Read history.csv and task.json as in the parent. Compute gap_days = (target_end_date - last_date).days. If gap_days <= 28 (short-lag branch): (1) target_last_year = target_end_date - 364 days; find closest observation -> seasonal_val. (2) For each of the last K=4 weeks in the history (weeks at indices -4, -3, -2, -1), compute date_i - 364 days and find the closest observation in history -> last_year_i. Compute ratio_i = admissions_i / last_year_i if last_year_i > 0, else skip. (3) If at least 2 valid ratios exist, assign t = 0,1,2,... to the valid ratios in chronological order and fit a least-squares line ratio(t) = a + b*t. Extrapolate to t_target = (target_end_date - last_date).days / 7 + t_last (i.e., the number of weeks from the last valid ratio to the target). ratio_target = a + b * t_target. Clip ratio_target to [0.1, 5.0]. (4) If fewer than 2 valid ratios, fall back to the parent's single-point ratio: ratio_target = last_val / recent_last_year (clipped to [0.1, 5.0]), where recent_last_year is the observation closest to last_date - 364 days. (5) seasonal_ratio_pred = seasonal_val * ratio_target. (6) persistence = last_val. (7) prediction = sqrt(max(seasonal_ratio_pred, 0) * max(persistence, 1.0)). (8) Clamp to max(0, prediction). If nonfinite, fall back to last_val, then 0. If gap_days > 28, use the parent's long-lag logic unchanged. Fallback for empty history: write 0.0.", "rationale": "In the short_lag fixed input, recent values are 7, 0, 5, 7, 15, 55 showing rapid acceleration. The parent uses only the single last value (55) divided by last year's same-period value (88) as the ratio, ignoring that the ratio may be changing week-to-week. The calendar rows (2023-11-25=178, 2023-11-11=88) confirm last year's value roughly doubled over 2 weeks, so the shape ratio is large; if this year's ratio is also increasing, the constant-ratio assumption under-predicts the target.", "title": "Ratio-trend extrapolation for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "Enters short-lag branch (gap=14<=28); at least 2 valid YoY ratios are computed from the last 4 weeks; prediction is finite and nonnegative; the trend-extrapolated ratio differs from the single-point ratio 55/88=0.625, confirming the mechanism is active."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 329.32536464433946. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Phase-ratio adjustment for long lag in weekly NY influenza admissions forecasting.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days (short-lag branch):
    1. Compute target_last_year = target_end_date - 364 days.
    2. Find the observation closest to target_last_year; call its value seasonal_val.
    3. Compute last_obs_last_year = last_date - 364 days.
    4. Find the observation closest to last_obs_last_year; call its value recent_last_year.
    5. If recent_last_year > 0: seasonal_ratio_pred = seasonal_val * (last_val / recent_last_year).
       Else: seasonal_ratio_pred = last_val (persistence fallback).
    6. persistence = last_val.
    7. prediction = sqrt(max(seasonal_ratio_pred, 0) * max(persistence, 1)).
    8. Clamp to max(0, prediction).
  - If gap > 28 days (long-lag branch):
    1. target_last_year = target_end_date - 364 days.
    2. seasonal_naive = admissions closest to target_last_year; if missing, seasonal_naive = last_val.
    3. current_phase = last_val.
    4. phase_last_date = last_date - 364 days.
    5. phase_last_year = admissions closest to phase_last_date; if missing, phase_last_year = last_val.
    6. If phase_last_year > 0: raw_ratio = current_phase / phase_last_year, else raw_ratio = 1.
    7. clip_ratio = clip(raw_ratio, 0.25, 4.0); phase_ratio = sqrt(clip_ratio).
    8. ratio_forecast = seasonal_naive * phase_ratio.
    9. prediction = sqrt(max(seasonal_naive, 0) * max(ratio_forecast, 0)).
    10. If nonfinite, fall back to seasonal_naive, then last_val, then 0.

Applicability:
  - Short gaps (<= 28 days): Geometric mean of seasonal-ratio and persistence hedges between
    the seasonal trajectory shape and the most recent level.
  - Long gaps (> 28 days): The last observation is from a different seasonal phase. Instead of
    pure seasonal naive (which ignores current season intensity), we scale the last-year target
    by a sqrt-shrunk, clipped ratio of current phase to last-year phase, then geometrically blend
    with seasonal naive. This captures cases where the current season is much stronger or weaker
    than last year at a comparable phase.

Deviation from plan: None. The implementation follows the direction exactly.
"""

import json
import math
import os
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to observations available by issue_date (safety)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if df.empty:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag branch: geometric mean of seasonal-ratio and persistence
        target_last_year = target_end_date - pd.Timedelta(days=364)

        # Find observation closest to target_last_year
        diffs_seasonal = (df["date"] - target_last_year).abs()
        idx_seasonal = diffs_seasonal.idxmin()
        seasonal_val = float(df["admissions"].iloc[idx_seasonal])

        # Find observation closest to last_date - 364 days
        last_obs_last_year = last_date - pd.Timedelta(days=364)
        diffs_recent = (df["date"] - last_obs_last_year).abs()
        idx_recent = diffs_recent.idxmin()
        recent_last_year = float(df["admissions"].iloc[idx_recent])

        if recent_last_year > 0:
            ratio = last_val / recent_last_year
            seasonal_ratio_pred = seasonal_val * ratio
        else:
            seasonal_ratio_pred = last_val

        persistence = last_val
        prediction = (max(seasonal_ratio_pred, 0.0) * max(persistence, 1.0)) ** 0.5
    else:
        # Long-lag branch: phase-ratio adjustment
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        seasonal_naive = float(df["admissions"].iloc[idx])

        current_phase = last_val

        phase_last_date = last_date - pd.Timedelta(days=364)
        diffs_phase = (df["date"] - phase_last_date).abs()
        idx_phase = diffs_phase.idxmin()
        phase_last_year = float(df["admissions"].iloc[idx_phase])

        if phase_last_year > 0:
            raw_ratio = current_phase / phase_last_year
        else:
            raw_ratio = 1.0

        clip_ratio = min(max(raw_ratio, 0.25), 4.0)
        phase_ratio = math.sqrt(clip_ratio)

        ratio_forecast = seasonal_naive * phase_ratio
        prediction = math.sqrt(max(seasonal_naive, 0.0) * max(ratio_forecast, 0.0))

        # Fallback for nonfinite
        if not math.isfinite(prediction):
            prediction = seasonal_naive
        if not math.isfinite(prediction):
            prediction = last_val
        if not math.isfinite(prediction):
            prediction = 0.0

    # Clamp to nonnegative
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
