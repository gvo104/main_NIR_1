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

sample_id: n045. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n021-d001", "hypothesis": "The current short-lag blend (0.6*trend + 0.4*persistence) ignores the seasonal position entirely. Adding the ratio-adjusted 52-week seasonal naive as a third component (0.4*trend + 0.3*persistence + 0.3*seasonal_naive) anchors the forecast to the expected seasonal level, reducing error when the 4-point trend is noisy or misleading at seasonal turning points (e.g., onset or decline).", "implementation_instructions": "1. Load history.csv and task.json as before.\n2. Compute gap_days = (target_end_date - last_obs_date).days.\n3. If gap_days <= 21: compute three components: (a) trend_pred = OLS one-step extrapolation from last min(4,n) observations, clipped to >=0; (b) persistence = last observed value; (c) seasonal_naive = 52-week analogue (target_end_date - 364 days) with multiplicative ratio adjustment (recent_mean of last 4 obs divided by base_mean of 4 obs ending at the analogue index, ratio clipped to [0.1, 10]). If no analogue found within ±7 days, fall back to target - 365 days. If still not found, seasonal_naive = persistence.\n4. prediction = 0.4*trend_pred + 0.3*persistence + 0.3*seasonal_naive.\n5. If gap_days > 21: use the raw 52-week analogue (no ratio) as in Direction 1, or keep existing logic if not combining.\n6. Fallbacks: if n < 2, trend_pred = persistence. If any component is non-finite, replace with persistence. Clip final to max(0, value).\n7. Required inputs: history.csv, task.json. No new dependencies.", "rationale": "In the short_lag case, the 52-week analogue is 2023-11-25 (102 admissions). The recent 4 observations (5,12,27,34) show strong acceleration, giving a high trend estimate (~44) and persistence of 34. The parent predicts 0.6*44+0.4*34=40. The seasonal naive with ratio (recent_mean=19.5, base_mean around the analogue) provides an independent estimate anchored to last year's same-week level. Blending it in at 30% weight should stabilize forecasts across the 28 short-lag origins, particularly at seasonal transitions where 4-point trends are most volatile.", "title": "Three-way blend with seasonal anchor for short-lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"], "expected": "gap_days = 14 <= 21, so short-lag branch. The three components are: trend from last 4 (5,12,27,34) giving ~44; persistence = 34; seasonal naive anchored to 2023-11-25 (102) with ratio adjustment. The prediction should be a weighted blend (0.4*~44 + 0.3*34 + 0.3*seasonal_naive) that is lower than the parent's 0.6*44+0.4*34=40 when the seasonal naive is below trend, providing a stabilizing anchor."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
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
