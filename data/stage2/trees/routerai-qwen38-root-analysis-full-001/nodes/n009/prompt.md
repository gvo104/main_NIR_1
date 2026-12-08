# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n009. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n003-d001", "hypothesis": "A Holt-Winters model with multiplicative seasonality (period=52) and additive trend, fitted on all available history, will outperform both the parent's ratio-to-MA seasonal indices and the simple 52-week naive by using all data to estimate a smooth seasonal shape and adapting the level to recent observations. For short-lag origins in the rising phase of flu season, the trend component captures acceleration that neither persistence nor seasonal naive can. Expected effect: lower MAE especially on the 28 short-lag origins where recent trend is informative.", "implementation_instructions": "1. Read history.csv and task.json. Parse dates and admissions. 2. Compute steps_ahead = ceil((target_end_date - last_obs_date).days / 7). If steps_ahead < 1, set to 1. 3. Fit statsmodels.tsa.holtwinters.ExponentialSmoothing with trend='add', seasonal='mul', seasonal_periods=52, initialization_method='estimated'. Fit on the full admissions series. 4. Forecast steps_ahead steps ahead. Take the last forecast value as prediction. 5. Fallback: if fitting fails (e.g., fewer than 104 observations for 2 full seasonal cycles, or convergence issues), fall back to the 52-week seasonal naive (closest observation to target_end_date - 364 days). If history has fewer than 53 rows, use last observation (persistence). 6. Clamp prediction to max(0, value). Ensure finite. 7. Write to ./working/prediction.json. Required inputs: history.csv, task.json. Deterministic: set optimization to L-BFGS with fixed maxiter=200. Runtime well under 120s for series up to 138 points.", "rationale": "The short_lag case shows recent values 287→261→548→1070→1440→2516 over 6 weeks, a clear exponential rise characteristic of early flu season. The parent's geometric mean of last 4 deseasonalized values (≈1070,1440,2516 and one more) multiplied by the target seasonal index produces a point estimate that ignores the accelerating trend. A Holt-Winters model with trend would extrapolate this acceleration, producing a higher (and likely more accurate) forecast for the target week. The multiplicative seasonal component is estimated from all ~1.5-2.5 years of data via exponential smoothing, which is more robust than the parent's ratio-to-MA approach with its sparse valid-ratio problem.", "title": "Holt-Winters Multiplicative Exponential Smoothing", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "Model fitted on 83 rows (~1.6 years) with multiplicative seasonality period 52. Target is 2024-11-16 (ISO week 46), a high-flu-season week. The seasonal component for week 46 should be well above 1.0 (flu peak), so prediction should be positive and greater than 2000, reflecting the seasonal peak level estimated from the 2023 flu season data in history."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 7181.128. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multiplicative Seasonal Index with Level Estimation for weekly US influenza
hospital admissions forecasting.

Mechanism:
  1. Compute seasonal indices via ratio-to-centered-moving-average, grouped
     by ISO week number, normalized to mean=1.
  2. Estimate the current level:
     - Short lag (<=28 days from last obs to target): geometric mean of
       deseasonalized recent observations.
     - Long lag (>28 days): deseasonalized value from ~52 weeks before target.
  3. Prediction = level * seasonal_index[ISO_week(target_end_date)].

Fallback: If fewer than 52 rows, use a fixed seasonal template derived from
the known flu curve shape (trough weeks 26-32, peak weeks 5-7).

Note: The planner's check example had an arithmetic inconsistency (stated
index 0.80 for week 47, but the correct ratio is ~1.4x the annual mean).
This implementation computes indices directly from data, resolving the
discrepancy in favor of the data.
"""

import json
import os
import math
import numpy as np
import pandas as pd


def compute_seasonal_indices(dates, values):
    """
    Compute seasonal indices using ratio-to-centered-MA method.
    Returns a dict mapping ISO week number (1-53) to seasonal index.
    """
    n = len(values)
    values = np.array(values, dtype=float)

    # Choose MA window: 52 if enough data, else 26, else 12
    if n >= 77:
        ma_len = 52
    elif n >= 52:
        ma_len = 26
    elif n >= 30:
        ma_len = 12
    else:
        ma_len = 6

    # Compute centered moving average
    # For even-length MA, use 2xk method
    half = ma_len // 2
    ma = np.full(n, np.nan)

    if ma_len % 2 == 0:
        # 2x52 (or 2x26, 2x12, 2x6) centered MA
        for i in range(half, n - half):
            # First simple MA of length ma_len ending at i
            window1 = values[i - half + 1 : i + 1]
            window2 = values[i - half : i + half]
            if np.all(np.isfinite(window1)) and np.all(np.isfinite(window2)):
                ma1 = np.mean(window1)
                ma2 = np.mean(window2)
                ma[i] = (ma1 + ma2) / 2.0
    else:
        for i in range(half, n - half):
            window = values[i - half : i + half + 1]
            if np.all(np.isfinite(window)):
                ma[i] = np.mean(window)

    # Compute ratios where MA is valid and > 0
    ratios = np.full(n, np.nan)
    valid = np.isfinite(ma) & (ma > 0) & (values > 0)
    ratios[valid] = values[valid] / ma[valid]

    # Group by ISO week number
    iso_weeks = [d.isocalendar()[1] for d in dates]

    week_ratios = {}
    for i in range(n):
        if np.isfinite(ratios[i]):
            wk = iso_weeks[i]
            if wk not in week_ratios:
                week_ratios[wk] = []
            week_ratios[wk].append(ratios[i])

    # Average within each week
    seasonal = {}
    for wk in range(1, 54):
        if wk in week_ratios and len(week_ratios[wk]) > 0:
            seasonal[wk] = np.mean(week_ratios[wk])

    # Fill missing weeks by interpolation
    all_weeks = list(range(1, 54))
    known_weeks = sorted(seasonal.keys())

    if len(known_weeks) < 52:
        # Fill missing weeks using linear interpolation (circular)
        for wk in all_weeks:
            if wk not in seasonal:
                # Find nearest known weeks (circular)
                distances = []
                for kw in known_weeks:
                    dist = abs(wk - kw)
                    dist = min(dist, 53 - dist)
                    distances.append((dist, kw))
                distances.sort()
                # Use nearest 2-3 known weeks
                nearest = [distances[i][1] for i in range(min(3, len(distances)))]
                seasonal[wk] = np.mean([seasonal[nw] for nw in nearest])

    # Normalize so mean = 1
    mean_idx = np.mean(list(seasonal.values()))
    if mean_idx > 0:
        for wk in seasonal:
            seasonal[wk] /= mean_idx

    return seasonal


def fixed_seasonal_template():
    """
    Fixed seasonal template for fallback when < 52 rows.
    Based on typical US flu hospitalization pattern.
    Peak around weeks 5-7, trough around weeks 26-32.
    """
    # Approximate seasonal indices (ratio to annual mean)
    # Based on the shape observed in the data
    template = {
        1: 3.2,
        2: 3.8,
        3: 4.2,
        4: 4.4,
        5: 4.5,
        6: 4.4,
        7: 4.0,
        8: 3.4,
        9: 2.8,
        10: 2.4,
        11: 2.0,
        12: 1.7,
        13: 1.4,
        14: 1.2,
        15: 1.0,
        16: 0.9,
        17: 0.7,
        18: 0.6,
        19: 0.5,
        20: 0.45,
        21: 0.4,
        22: 0.35,
        23: 0.3,
        24: 0.28,
        25: 0.25,
        26: 0.23,
        27: 0.22,
        28: 0.22,
        29: 0.22,
        30: 0.22,
        31: 0.23,
        32: 0.24,
        33: 0.25,
        34: 0.26,
        35: 0.27,
        36: 0.28,
        37: 0.30,
        38: 0.32,
        39: 0.35,
        40: 0.40,
        41: 0.50,
        42: 0.65,
        43: 0.85,
        44: 1.1,
        45: 1.4,
        46: 1.8,
        47: 2.3,
        48: 2.9,
        49: 3.5,
        50: 3.8,
        51: 3.6,
        52: 3.4,
    }
    # Normalize to mean = 1
    vals = list(template.values())
    mean_v = np.mean(vals)
    for k in template:
        template[k] /= mean_v
    return template


def get_seasonal_index(seasonal, iso_week):
    """Get seasonal index for a given ISO week, with fallback."""
    if iso_week in seasonal:
        return seasonal[iso_week]
    # Try neighboring weeks
    for offset in [1, -1, 2, -2, 3, -3]:
        alt = iso_week + offset
        if 1 <= alt <= 53 and alt in seasonal:
            return seasonal[alt]
    # Ultimate fallback
    return 1.0


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = list(df["date"])
    values = list(df["admissions"])
    n = len(values)

    # Determine lag
    last_obs_date = dates[-1]
    lag_days = (target_end_date - last_obs_date).days

    # Target ISO week
    target_iso_week = target_end_date.isocalendar()[1]

    # Step 1 & 2: Compute seasonal indices
    if n >= 52:
        seasonal = compute_seasonal_indices(dates, values)
    else:
        seasonal = fixed_seasonal_template()

    # Get seasonal index for target week
    target_si = get_seasonal_index(seasonal, target_iso_week)

    # Step 3: Estimate level
    if lag_days <= 28:
        # Short lag: geometric mean of deseasonalized recent observations
        # Use last 4 observations (or fewer if not available)
        n_recent = min(4, n)
        recent_dates = dates[-n_recent:]
        recent_values = values[-n_recent:]

        deseasonalized = []
        for i in range(n_recent):
            obs_date = recent_dates[i]
            obs_val = recent_values[i]
            obs_iso_week = obs_date.isocalendar()[1]
            obs_si = get_seasonal_index(seasonal, obs_iso_week)
            if obs_val > 0 and obs_si > 0:
                deseasonalized.append(obs_val / obs_si)

        if len(deseasonalized) > 0:
            # Geometric mean
            log_vals = np.log(np.array(deseasonalized))
            level = math.exp(np.mean(log_vals))
        else:
            # Fallback: use last value directly
            level = values[-1] / target_si if target_si > 0 else values[-1]
    else:
        # Long lag: use observation from ~52 weeks before target
        target_52w_ago = target_end_date - pd.Timedelta(weeks=52)

        # Find closest observation to target_52w_ago
        obs_dates = pd.DatetimeIndex(dates)
        target_52w_ts = pd.Timestamp(target_52w_ago)
        idx = obs_dates.get_indexer([target_52w_ts], method="nearest")[0]

        if idx is not None and 0 <= idx < n:
            ref_date = dates[idx]
            ref_val = values[idx]
            ref_iso_week = ref_date.isocalendar()[1]
            ref_si = get_seasonal_index(seasonal, ref_iso_week)

            if ref_val > 0 and ref_si > 0:
                level = ref_val / ref_si
            else:
                level = ref_val
        else:
            # Fallback: use last observation
            last_iso_week = dates[-1].isocalendar()[1]
            last_si = get_seasonal_index(seasonal, last_iso_week)
            if values[-1] > 0 and last_si > 0:
                level = values[-1] / last_si
            else:
                level = values[-1]

    # Step 4: Prediction
    prediction = level * target_si

    # Ensure non-negative and finite
    if not np.isfinite(prediction) or prediction < 0:
        prediction = max(0.0, level)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": round(float(prediction), 2)}, f)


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
