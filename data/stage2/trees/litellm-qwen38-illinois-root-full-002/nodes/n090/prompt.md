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

sample_id: n090. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n044-d000", "hypothesis": "During flu season ramp-up, 4-point linear trend extrapolation underestimates because weekly growth is super-linear (accelerating). A seasonal-ratio method—last year's target-position value scaled by the current-to-last-year intensity ratio at the most recent observation—captures both the seasonal shape and current intensity, yielding a higher and more accurate forecast when the season is ramping.", "implementation_instructions": "1. Load history.csv and task.json. Compute gap_days = (target_end_date - last_obs_date).days.\n2. If gap_days <= 21 (short-lag branch):\n   a. target_analogue_date = target_end_date - 364 days. Find closest observation within ±7 days → target_analogue_val.\n   b. recent_analogue_date = last_obs_date - 364 days. Find closest observation within ±7 days → recent_analogue_val.\n   c. If recent_analogue_val > 0: ratio = last_obs_val / recent_analogue_val. Else: ratio = 1.0.\n   d. If target_analogue_val is found: prediction = target_analogue_val * ratio.\n   e. Fallback (target_analogue not found): use parent's 0.6*trend + 0.4*persistence.\n3. If gap_days > 21 (long-lag branch): keep parent's raw 52-week analogue logic unchanged.\n4. Clip to max(0, prediction); ensure finite. Write to ./working/prediction.json.", "rationale": "In the short_lag case, the last 4 values (5, 12, 27, 34) show accelerating growth. The parent's linear trend gives ~45 and the blended prediction ~41. But last year at the target position (2023-11-25) the value was 102, and last year at the recent position (2023-11-11) was 54. The ratio 34/54 ≈ 0.63 applied to 102 gives ~64, reflecting that the current season is tracking at about 63% of last year's intensity but still ramping toward much higher values than linear extrapolation suggests.", "title": "Seasonal-ratio short-lag forecast", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Enters short-lag branch (gap=14). Ratio = 34/54 ≈ 0.63. Prediction ≈ 0.63 × 102 ≈ 64, which exceeds the parent's ~41 because the seasonal template (102 at target position) dominates over linear extrapolation during ramp-up."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 241.32285714285717. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Pure seasonal analogue for long-lag origins in weekly Illinois influenza
hospital admissions forecasting.

Mechanism:
  1. Load history.csv and task.json.
  2. Compute gap_days = (target_end_date - last_obs_date).days.
  3. If gap_days > 21 (long-lag branch):
     - Compute analogue_date = target_end_date - 364 days.
     - Find the closest observation to analogue_date in the series.
     - If found within ±7 days, use that value directly as the prediction
       (raw analogue, no ratio adjustment).
     - If no observation within ±7 days, try target_end_date - 365 days.
     - If still not found, fall back to persistence (last observed value).
  4. If gap_days <= 21 (short-lag branch):
     - Compute one-step linear trend extrapolation from last min(4, n) obs.
     - Compute persistence (last observed value).
     - prediction = 0.6 * trend_pred + 0.4 * persistence.
  5. Fallbacks: empty series → 0. No analogue found → persistence.
     Clip final prediction to max(0, value) and ensure finite.

Rationale:
  For long-lag origins (gap > 21 days), the parent's 4-point trend
  extrapolation from stale data (e.g., April peak decline) is unreliable,
  and the multiplicative ratio (recent_mean/base_mean) is computed at
  mismatched seasonal positions, inflating the forecast. Using the raw
  52-week analogue value directly removes both sources of bias.

Control check:
  target_end_date = 2024-11-16, last_obs = 2024-04-27 (86).
  gap_days = 203 > 21 → long-lag branch.
  analogue_date = 2024-11-16 - 364 days = 2023-11-18.
  Closest observation is 2023-11-18 with value 72.
  Prediction = 72.
"""

import json
import os
import numpy as np
import pandas as pd


def load_history(path):
    """Load history.csv and return a float Series indexed by date, sorted."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    series = df.set_index("date")["admissions"].astype(float)
    return series


def find_closest_within(series, target_date, max_offset_days=7):
    """
    Find the value in series closest to target_date.
    Returns (value, date) if within max_offset_days, else (None, None).
    """
    if len(series) == 0:
        return None, None
    idx = series.index.get_indexer([target_date], method="nearest")[0]
    if idx >= 0:
        obs_date = series.index[idx]
        if abs((obs_date - target_date).days) <= max_offset_days:
            return float(series.iloc[idx]), obs_date
    return None, None


def compute_trend(series):
    """
    One-step linear extrapolation from the last min(4, n) observations.
    Returns trend_pred (clipped to >= 0).
    """
    n = len(series)
    k = min(4, n)
    if k < 2:
        return float(series.iloc[-1])

    y = series.iloc[-k:].values.astype(float)
    x = np.arange(k, dtype=float)

    coeffs = np.polyfit(x, y, 1)
    slope = coeffs[0]
    intercept = coeffs[1]

    # One step beyond last x (which is k-1), so next x = k
    trend_pred = intercept + slope * k
    trend_pred = max(0.0, float(trend_pred))

    if not np.isfinite(trend_pred):
        trend_pred = float(series.iloc[-1])

    return trend_pred


def main():
    # Load task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Load history
    series = load_history("./input/history.csv")

    if len(series) == 0:
        prediction = 0.0
    else:
        persistence = float(series.iloc[-1])

        # Determine gap in days between last observation and target
        gap_days = (target_end_date - series.index[-1]).days

        if gap_days > 21:
            # Long-lag branch: pure seasonal analogue (no ratio adjustment)
            analogue_date = target_end_date - pd.Timedelta(days=364)
            val, _ = find_closest_within(series, analogue_date, max_offset_days=7)

            if val is None:
                # Try 365-day analogue as fallback
                analogue_date = target_end_date - pd.Timedelta(days=365)
                val, _ = find_closest_within(series, analogue_date, max_offset_days=7)

            if val is None:
                # No analogue found; fall back to persistence
                prediction = persistence
            else:
                prediction = val
        else:
            # Short-lag branch: 0.6 * trend + 0.4 * persistence
            trend_pred = compute_trend(series)
            prediction = 0.6 * trend_pred + 0.4 * persistence

    # Ensure nonnegative and finite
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
