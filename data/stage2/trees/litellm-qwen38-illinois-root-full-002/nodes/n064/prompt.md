# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n064. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n031-d000", "hypothesis": "Averaging the year-over-year ratio over the last 3-4 weeks (each week compared to its own 365-day-prior analogue) reduces variance in the ratio estimate versus using only the single last week. This should improve MAE on the 28 short-lag origins where the single-week ratio is noisy, especially when the last observation is at an unusual point in the seasonal curve.", "implementation_instructions": "1. Read history.csv and task.json as in the parent. 2. Compute target_lag = (target_end_date - last_obs_date).days. 3. If target_lag <= 56 (short-lag path): a. Determine k = min(4, n-1) weeks to use (at least 2). b. For each of the last k weeks (dates d_i), find its analogue a_i = closest history row to (d_i - 365 days) within 42 days. c. Compute mean_current = mean of the k weekly values. d. Compute mean_prior = mean of the k analogue values (exclude any where analogue is None or value is 0; if fewer than 2 valid pairs, fall back to single-week ratio). e. ratio = mean_current / mean_prior, clamped to [0.2, 5.0]. f. prediction = A * ratio where A is the target's analogue as in the parent. 4. If target_lag > 56: keep the parent's season-peak scaling unchanged. 5. Clamp to max(0, prediction); ensure finite. Fallback: if fewer than 2 valid (current, analogue) pairs exist, use the parent's single-week ratio. If no analogue for target, use last_obs_value.", "rationale": "The parent's short-lag path uses ratio = last_obs_value / B where B is the single-week analogue of the last observation. In the short_lag case, the last 6 weeks show values 2, 1, 5, 12, 27, 34 — a clear upward trend. The single-week ratio (34/54 ≈ 0.63) is dominated by one data point. Averaging over 3-4 weeks gives a more stable estimate of the seasonal intensity ratio.", "title": "Multi-week ratio smoothing for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Prediction is positive, finite, and the ratio is computed from at least 3 weekly values (34, 27, 12) divided by the mean of their respective 365-day-prior analogues, yielding a value different from the single-week ratio prediction of approximately 64.2."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 258.9058217694874. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Analogue with year-over-year ratio correction and season-peak scaling for weekly Illinois influenza hospital admissions.

Mechanism:
1. Read history.csv and task.json.
2. Compute target_lag = (target_end_date - last_obs_date).days.
3. Find A = closest history value to (target_end_date - 365) within 42 days. If A is None, fall back to last_obs_value.
4. If target_lag <= 56: use parent's logic (single-week ratio).
   - Find B = closest history value to (last_obs_date - 365) within 42 days.
   - If B > 0: ratio = last_obs_value / B, clamped to [0.2, 5.0]; prediction = A * ratio.
   - Otherwise: prediction = A.
5. If target_lag > 56: season-peak ratio scaling.
   a. Current season window: last 26 weeks of history (from last_obs_date - 182 days to last_obs_date).
   b. current_peak = max admissions in this window.
   c. Prior window: same calendar window shifted back 365 days.
   d. prior_peak = max admissions in history falling in the prior window.
   e. If prior_peak > 0: season_ratio = current_peak / prior_peak, clamped to [0.3, 3.0]. prediction = A * season_ratio.
   f. If prior_peak == 0 or not found: prediction = A (raw analogue fallback).
6. Clamp to max(0, prediction); ensure finite.

Rationale: For long-lag origins (target 5-7 months ahead), the raw last-year analogue ignores
whether the current flu season is stronger or weaker than last year's. Scaling the analogue
by the ratio of the current season's peak to last year's peak at the same calendar window
captures this season-level intensity shift, which the parent's point-level ratio cannot access
when the last observation is in a different season.

Control check (sample n031):
- target_end_date = 2024-11-16, last_obs = 2024-04-27 (86 admissions)
- target_lag = 203 days > 56
- A: analogue_date = 2023-11-17, closest is 2023-11-18 (72), diff=1 day
- Current window: 2023-10-27 to 2024-04-27, current_peak = 216 (2024-03-23)
- Prior window: 2022-10-27 to 2023-04-27, prior_peak = max in that range
- season_ratio = 216 / prior_peak, clamped to [0.3, 3.0]
- prediction = 72 * season_ratio (positive, finite, differs from raw analogue 72)
"""

import json
import os

import numpy as np
import pandas as pd


def find_closest_analogue(df, target_date, max_days=42):
    """Find the row in df closest to target_date within max_days.
    Returns (value, date_diff_days) or (None, None) if no match."""
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs.iloc[idx].days
    if min_diff_days <= max_days:
        return float(df["admissions"].iloc[idx]), min_diff_days
    return None, None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_obs_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])

    # Step 3: Compute analogue for target
    analogue_date = target_end_date - pd.Timedelta(days=365)
    A, A_diff = find_closest_analogue(df, analogue_date, max_days=42)

    if A is None:
        # Fallback - no adequate analogue for target
        prediction = last_obs_value
    else:
        # Step 2: Compute target lag
        target_lag = (target_end_date - last_obs_date).days

        if target_lag <= 56:
            # Short-lag: parent's logic (single-week ratio)
            last_analogue_date = last_obs_date - pd.Timedelta(days=365)
            B, B_diff = find_closest_analogue(df, last_analogue_date, max_days=42)

            if B is not None and B > 0:
                ratio = last_obs_value / B
                ratio = float(np.clip(ratio, 0.2, 5.0))
                prediction = A * ratio
            else:
                prediction = A
        else:
            # Long-lag: season-peak ratio scaling
            # (a) Current season window: last 26 weeks of history
            window_start = last_obs_date - pd.Timedelta(weeks=26)
            window_end = last_obs_date

            # (b) current_peak = max admissions in current window
            current_window = df[
                (df["date"] >= window_start) & (df["date"] <= window_end)
            ]
            if len(current_window) > 0:
                current_peak = float(current_window["admissions"].max())
            else:
                current_peak = last_obs_value

            # (c) Prior window: same calendar window shifted back 365 days
            prior_window_start = window_start - pd.Timedelta(days=365)
            prior_window_end = window_end - pd.Timedelta(days=365)

            # (d) prior_peak = max admissions in history falling in prior window
            prior_window = df[
                (df["date"] >= prior_window_start) & (df["date"] <= prior_window_end)
            ]
            if len(prior_window) > 0:
                prior_peak = float(prior_window["admissions"].max())
            else:
                prior_peak = 0.0

            # (e) Apply season ratio
            if prior_peak > 0:
                season_ratio = current_peak / prior_peak
                season_ratio = float(np.clip(season_ratio, 0.3, 3.0))
                prediction = A * season_ratio
            else:
                # (f) Fallback: raw analogue
                prediction = A

    # Clamp and ensure finite
    prediction = float(prediction)
    prediction = max(0.0, prediction)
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
