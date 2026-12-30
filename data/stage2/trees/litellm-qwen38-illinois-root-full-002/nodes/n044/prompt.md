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

sample_id: n044. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n021-d000", "hypothesis": "For gaps > 21 days, the 4-point trend extrapolation from stale data (e.g., April peak) is unreliable and the multiplicative ratio (recent_mean/base_mean) is computed at mismatched seasonal positions, inflating the forecast. Replacing the long-lag blend with the raw 52-week analogue value (no ratio) should reduce MAE on the 7 long-lag origins by removing two sources of bias.", "implementation_instructions": "1. Load history.csv and task.json as before.\n2. Compute gap_days = (target_end_date - last_obs_date).days.\n3. If gap_days > 21: compute analogue_date = target_end_date - 364 days. Find the closest observation to analogue_date in the series. If found within ±7 days, use that value directly as the prediction (no ratio adjustment). If no observation within ±7 days, try target_end_date - 365 days. If still not found, fall back to persistence (last observed value).\n4. If gap_days <= 21: keep the existing short-lag logic (0.6*trend + 0.4*persistence) unchanged.\n5. Fallbacks: if series is empty, predict 0. If no analogue found at all, use persistence. Clip final prediction to max(0, value) and ensure finite.\n6. Required inputs: history.csv (date, admissions), task.json (target_end_date). No new dependencies needed.", "rationale": "In the long_lag case, the last observation is 2024-04-27 (86, declining from peak ~216) and the 52-week analogue is 2023-11-18 (72). The parent's trend extrapolates the April decline forward (yielding ~45) and the ratio-adjusted seasonal naive inflates 72 to ~144 by comparing April peak mean to November baseline mean. The true value at 2024-11-16 is likely in the 30-60 range based on the ramp-up visible in the short_lag recent rows (27 on Nov 2, 34 on Nov 9), making the raw analogue of 72 far closer than the parent's ~94.", "title": "Pure seasonal analogue for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2024-04-20"], "expected": "gap_days = 203 > 21, so long-lag branch is taken. The 52-week analogue of 2024-11-16 is 2023-11-18 with value 72. The prediction should equal 72 (raw analogue, no ratio), not the parent's ~94.5 which blends a stale trend with an inflated ratio-adjusted value."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 258.0027221973983. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Short-window trend extrapolation with seasonal fallback for weekly Illinois
influenza hospital admissions.

Mechanism:
  1. Load history.csv and task.json.
  2. Compute a one-step linear trend extrapolation from the last min(4, n)
     observations using OLS (numpy polyfit degree 1).
  3. Compute persistence (last observed value).
  4. Compute seasonal naive: 52-week analogue (target_end_date - 364 days)
     with multiplicative ratio adjustment (same as parent).
  5. Determine gap_days = (target_end_date - last_observation_date).days.
  6. If gap_days <= 21: prediction = 0.6 * trend_pred + 0.4 * persistence.
  7. If gap_days > 21: prediction = 0.5 * trend_pred + 0.5 * seasonal_naive.
  8. Fallbacks: if k < 2, trend_pred = persistence. If any component is
     non-finite, replace with persistence. Final clip to max(0, prediction).

Rationale:
  When recent admissions show a clear directional trend (e.g., accelerating
  into flu season), a one-step linear extrapolation from the last 4
  observations captures momentum that both persistence and ratio-based
  seasonal naive discard. Blending this trend estimate with persistence for
  short-lag origins and with the seasonal analogue for long-lag origins
  should improve MAE by reducing systematic under- or over-forecast during
  seasonal transitions.

Deviation from plan: None. The implementation follows the instructions
exactly. The seasonal naive component reuses the parent's logic (52-week
analogue with multiplicative ratio clipped to [0.1, 10]).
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


def find_closest(series, target_date):
    """Find the value and positional index in series closest to target_date."""
    if len(series) == 0:
        return None, -1
    idx = series.index.get_indexer([target_date], method="nearest")[0]
    if idx >= 0:
        return float(series.iloc[idx]), idx
    return None, -1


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

    # OLS linear fit: y = intercept + slope * x
    coeffs = np.polyfit(x, y, 1)
    slope = coeffs[0]
    intercept = coeffs[1]

    # One step beyond last x (which is k-1), so next x = k
    trend_pred = intercept + slope * k
    trend_pred = max(0.0, float(trend_pred))

    if not np.isfinite(trend_pred):
        trend_pred = float(series.iloc[-1])

    return trend_pred


def compute_seasonal_naive(series, target_end_date):
    """
    Seasonal naive with multiplicative level adjustment (from parent).
    Uses 52-week analogue (target - 364 days) with ratio adjustment.
    """
    if len(series) < 52:
        # Insufficient data for a full seasonal cycle; use annual analogue directly
        analogue_date = target_end_date - pd.Timedelta(days=365)
        val, _ = find_closest(series, analogue_date)
        if val is None:
            return float(series.iloc[-1])
        return max(0.0, val)

    # Main mechanism: 52-week analogue with multiplicative level adjustment
    analogue_date = target_end_date - pd.Timedelta(days=364)
    A, idx_a = find_closest(series, analogue_date)

    # Check if the closest observation is within ±7 days of analogue_date
    if idx_a >= 0 and abs((series.index[idx_a] - analogue_date).days) > 7:
        # Fall back to annual analogue (target - 365 days)
        analogue_date = target_end_date - pd.Timedelta(days=365)
        A, idx_a = find_closest(series, analogue_date)

    if A is None:
        return float(series.iloc[-1])

    # recent_mean = mean of the last 4 observations
    n_recent = min(4, len(series))
    recent_mean = float(series.iloc[-n_recent:].mean())

    # base_mean = mean of up to 4 observations ending at idx_a
    start_idx = max(0, idx_a - 3)
    base_values = series.iloc[start_idx : idx_a + 1]

    if len(base_values) < 2 or float(base_values.mean()) == 0.0:
        ratio = 1.0
    else:
        base_mean = float(base_values.mean())
        ratio = recent_mean / base_mean
        # Clip ratio for robustness against extreme values
        ratio = float(np.clip(ratio, 0.1, 10.0))

    prediction = A * ratio
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = float(series.iloc[-1])

    return prediction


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

        # Compute trend
        trend_pred = compute_trend(series)

        # Compute seasonal naive
        seasonal_naive = compute_seasonal_naive(series, target_end_date)

        # Determine gap in days between last observation and target
        gap_days = (target_end_date - series.index[-1]).days

        if gap_days <= 21:
            prediction = 0.6 * trend_pred + 0.4 * persistence
        else:
            prediction = 0.5 * trend_pred + 0.5 * seasonal_naive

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
