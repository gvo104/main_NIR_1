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

sample_id: n065. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n031-d001", "hypothesis": "Modeling the YoY ratio (current/prior-year) as a time-varying process smoothed over the season provides a more robust seasonal adjustment than a single point ratio. When the current season is consistently stronger or weaker than last year, the smoothed ratio captures the average relative strength rather than being sensitive to one noisy week. Expected to match or beat the simple seasonal ratio by reducing variance in the ratio estimate.", "implementation_instructions": "1. Read ./input/history.csv and ./input/task.json. Filter to date <= issue_date. Sort by date. Build a dict mapping date→admissions for O(1) lookup.\n2. Compute lag = (target_end_date - last_date).days.\n3. If lag <= 21 (short-lag branch):\n   a. For each observation date d in history (last 30 weeks only), compute d_prior = d - 364 days. If d_prior exists in the dict and admissions[d_prior] > 0: record ratio_i = admissions[d] / admissions[d_prior].\n   b. Collect all (date, ratio_i) pairs, sort by date.\n   c. If no ratios available: fallback to persistence (forecast = last_val).\n   d. Otherwise: apply simple exponential smoothing with alpha=0.3: s_1 = r_1; s_t = 0.3*r_t + 0.7*s_{t-1}.\n   e. forecast = last_val * clamp(s_T, 0.1, 5.0) where s_T is the final smoothed value.\n4. If lag > 21 (long-lag branch):\n   a. analogue_date = target_end_date - 364 days. Find closest row within 7 days.\n   b. If not found: median of all admissions.\n5. Clamp to max(0, forecast). Replace non-finite with 0. Write to ./working/prediction.json.", "rationale": "The parent's Holt's method uses all history but ignores seasonality entirely. n014's single-ratio approach is better but discards information from earlier in the season about how the YoY relationship has been evolving. The short_lag case shows the last observation (55) is much lower than the prior-year comparable (88), suggesting a weaker season; earlier ratios in the season would confirm or contradict this pattern.", "title": "Smoothed year-over-year ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2024-11-02"], "expected": "Short-lag branch (lag=14≤21). At least one YoY ratio computed: 2024-11-09 matches 2023-11-11 giving 55/88≈0.625. Smoothed ratio is positive; forecast = 55 × smoothed_ratio > 0 and finite."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 484.9941455711434. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Holt's double exponential smoothing for short-lag forecasting of weekly
New York influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Filter to date <= issue_date.
  2. Compute lag = (target_end_date - last_observation_date).days.
  3. If lag <= 21 (short-lag branch):
     - Sort history by date, extract admissions series.
     - Initialize Holt's method: level_0 = first value,
       trend_0 = (second - first) if len >= 2 else 0.
     - Iterate with alpha=0.4, beta=0.2:
       level_t = alpha*y_t + (1-alpha)*(level_{t-1} + trend_{t-1})
       trend_t = beta*(level_t - level_{t-1}) + (1-beta)*trend_{t-1}
     - h = lag / 7.0 (forecast horizon in weeks)
     - Forecast = level_T + h * trend_T
     - Clip to nonnegative.
     - Fallback: if history has fewer than 3 rows, use seasonal-ratio logic.
  4. If lag > 21 (long-lag branch):
     - Seasonal naive: closest observation to (target_end_date - 364d)
       within 7 days. Fallback: median of all admissions.
  5. Clamp to nonnegative; replace non-finite with 0.
     If history is empty: prediction = 0.

Applicability: Works for all 35 rolling origins. The short-lag branch
replaces the parent's single-point seasonal ratio with a smoothed level
and trend estimated over the full history via exponential decay weights,
making it robust to single-week noise and adaptive to regime changes.

Deviations: None. Implements planner direction n014-d001 exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def _find_closest(df, target_ts, tol_days=7):
    """Return the admissions value at the row closest to target_ts within tol_days, or None."""
    if df.empty:
        return None
    diff = (df["date"] - target_ts).abs()
    mask = diff <= pd.Timedelta(days=tol_days)
    if not mask.any():
        return None
    closest_idx = diff[mask].idxmin()
    return float(df.loc[closest_idx, "admissions"])


def _holt_forecast(series, alpha=0.4, beta=0.2, h=2.0):
    """Apply Holt's double exponential smoothing and return h-step-ahead forecast."""
    y = series.values.astype(float)
    n = len(y)

    if n == 1:
        return float(y[0])

    # Initialize
    level = float(y[0])
    trend = float(y[1] - y[0])

    # Iterate from t=1 to n-1
    for t in range(1, n):
        level_t = alpha * y[t] + (1.0 - alpha) * (level + trend)
        trend_t = beta * (level_t - level) + (1.0 - beta) * trend
        level = level_t
        trend = trend_t

    forecast = level + h * trend
    return forecast


def _seasonal_ratio_fallback(history, target_end_date, last_date, last_val):
    """Parent's seasonal-ratio logic as fallback for very short history (< 3 rows)."""
    p_target_date = target_end_date - pd.Timedelta(days=364)
    p_target = _find_closest(history, p_target_date, tol_days=7)

    p_last_date = last_date - pd.Timedelta(days=364)
    p_last = _find_closest(history, p_last_date, tol_days=7)

    if last_val > 0 and p_last is not None and p_last > 0 and p_target is not None:
        factor = min(4.0, max(0.25, p_target / p_last))
        return last_val * factor
    else:
        return last_val


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Keep only observations published by issue_date
    history = history[history["date"] <= issue_date].reset_index(drop=True)

    if history.empty:
        prediction = 0.0
    else:
        last_date = history["date"].max()
        lag = (target_end_date - last_date).days

        if lag <= 21:
            # Short-lag branch: Holt's double exponential smoothing
            history_sorted = history.sort_values("date").reset_index(drop=True)
            series = history_sorted["admissions"]
            last_val = float(series.iloc[-1])

            if len(series) < 3:
                # Fallback to seasonal ratio for very short history
                prediction = _seasonal_ratio_fallback(
                    history, target_end_date, last_date, last_val
                )
            else:
                h = max(0.0, lag / 7.0)
                prediction = _holt_forecast(series, alpha=0.4, beta=0.2, h=h)
        else:
            # Long-lag branch: seasonal naive
            analogue_date = target_end_date - pd.Timedelta(days=364)
            prediction = _find_closest(history, analogue_date, tol_days=7)
            if prediction is None:
                prediction = float(history["admissions"].median())

    # Clamp to nonnegative and ensure finite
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
