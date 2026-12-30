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

sample_id: n092. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n045-d000", "hypothesis": "The multiplicative ratio adjustment compares peak-season values (March-April, ~150-200) to onset-season values (November, ~50-100), producing a ratio of ~2-3 that inflates the seasonal analogue to an unrealistic level. Removing the ratio for long-lag origins (gap > 21 days) and using the raw 52-week analogue should reduce MAE on the 7 long-lag origins where this distortion is most severe.", "implementation_instructions": "1. In compute_seasonal_naive, add a parameter or check for gap_days. 2. If gap_days > 21 (long-lag): skip the ratio adjustment entirely. Use the raw analogue value A (value at target_end_date - 364 days, or -365 if not found within 7 days). If no analogue found, fall back to persistence. 3. If gap_days <= 21 (short-lag): keep the existing ratio adjustment (recent_mean / base_mean, clipped [0.1, 10]) as before. 4. For long-lag, also consider averaging the analogue with the nearest 1-2 observations on either side (within 7 days) to reduce single-point noise. 5. Fallback: if no analogue within 14 days of target-364 or target-365, use persistence. If series has < 52 rows, use persistence directly.", "rationale": "In the long_lag case, recent_mean = mean(182,186,122,86) = 144 while the base window around 2023-11-18 (onset) would be ~60-70, giving a ratio of ~2-2.5. The seasonal naive becomes 72*2.3 ≈ 165, which is far too high for early November. The raw analogue (72) is a much better estimate of the onset-level admissions.", "title": "Remove ratio adjustment for long-lag seasonal naive", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Seasonal naive component equals raw value at 2023-11-18 (72) without ratio multiplication; final prediction is in range [0, 100] since seasonal-dominant blend of trend (~54) and raw seasonal (72) for a 203-day gap"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 282.6221109312538. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Three-way blend with seasonal anchor for short-lag origins for weekly Illinois
influenza hospital admissions.

Mechanism:
  1. Load history.csv and task.json.
  2. Compute gap_days = (target_end_date - last_obs_date).days.
  3. If gap_days <= 21: compute three components:
     (a) trend_pred = OLS one-step extrapolation from last min(4, n) observations, clipped to >= 0;
     (b) persistence = last observed value;
     (c) seasonal_naive = 52-week analogue (target_end_date - 364 days) with multiplicative
         ratio adjustment (recent_mean of last 4 obs / base_mean of 4 obs ending at analogue
         index, ratio clipped to [0.1, 10]). If no analogue within ±7 days, fall back to
         target - 365 days. If still not found, seasonal_naive = persistence.
     prediction = 0.4 * trend_pred + 0.3 * persistence + 0.3 * seasonal_naive.
  4. If gap_days > 21: prediction = 0.5 * trend_pred + 0.5 * seasonal_naive (same as parent).
  5. Fallbacks: if n < 2, trend_pred = persistence. If any component is non-finite,
     replace with persistence. Clip final to max(0, value).

Rationale:
  The parent's short-lag blend (0.6*trend + 0.4*persistence) ignores seasonal position.
  Adding the ratio-adjusted 52-week seasonal naive as a third component at 30% weight
  anchors the forecast to the expected seasonal level, reducing error when the 4-point
  trend is noisy or misleading at seasonal turning points (onset or decline).

Deviation from plan: None. The implementation follows the direction instructions exactly.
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
    Seasonal naive with multiplicative level adjustment.
    Uses 52-week analogue (target - 364 days) with ratio adjustment.
    Falls back to target - 365 days if no close match.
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
            # Three-way blend: trend + persistence + seasonal anchor
            prediction = 0.4 * trend_pred + 0.3 * persistence + 0.3 * seasonal_naive
        else:
            # Long-lag: blend trend with seasonal naive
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
