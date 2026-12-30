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

sample_id: n093. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n045-d001", "hypothesis": "n021 (trend-dominant, MAE 258.00) outperformed the parent (MAE 282.62) which diluted the trend signal with 30% persistence and 30% seasonal. A 0.7*trend + 0.3*seasonal blend (no persistence) for short-lag origins should recover n021-level accuracy while retaining the seasonal anchor as a stabilizer at turning points.", "implementation_instructions": "1. For gap_days <= 21 (short-lag): prediction = 0.7 * trend_pred + 0.3 * seasonal_naive. Remove the persistence term entirely. 2. Keep trend_pred as OLS one-step extrapolation from last min(4,n) observations, clipped to >= 0. 3. Keep seasonal_naive with ratio adjustment (appropriate for short-lag where recent and base windows are from similar seasonal positions). 4. For gap_days > 21 (long-lag): use 0.3 * trend_pred + 0.7 * seasonal_naive (seasonal-dominant, since one-step trend from peak-season decline is not informative 29 weeks ahead). 5. Fallbacks: if n < 2, trend = persistence. If seasonal_naive is non-finite, replace with trend_pred. Clip final to max(0, value). 6. All inputs from ./input/history.csv and ./input/task.json as before.", "rationale": "The parent's 0.4*trend + 0.3*persistence + 0.3*seasonal blend reduced the trend weight from its effective dominance in n021 to only 40%. In the short_lag case, the last 4 obs (5,12,27,34) show clear acceleration with trend_pred=45 vs persistence=34; the 30% persistence weight pulls the prediction down toward 34, away from the accelerating trend.", "title": "Trend-dominant short-lag blend without persistence", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Prediction exceeds 34 (persistence) because trend from last 4 obs (5,12,27,34) yields ~45 and 0.7*45 + 0.3*seasonal > 34; specifically prediction > 37 given seasonal_naive is positive"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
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
