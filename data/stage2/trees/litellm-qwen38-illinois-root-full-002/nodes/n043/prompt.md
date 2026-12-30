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

sample_id: n043. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n020-d001", "hypothesis": "For short-lag origins during seasonal transitions, a linear trend fit captures momentum that pure persistence misses (e.g., flu onset shows accelerating growth). For long-lag origins, the median of all available observations at the same calendar position across years is more robust than a single 52-week analogue, reducing sensitivity to one anomalous year.", "implementation_instructions": "1. Load history.csv, parse dates, sort. Load task.json for target_end_date.\n2. If series empty, write prediction=0 and exit.\n3. Compute gap_days = (target_end_date - series.index[-1]).days.\n4. If gap_days <= 21 (short-lag):\n   a. n_fit = min(6, len(series)). Take the last n_fit observations.\n   b. Fit a simple linear regression: x = [0,1,...,n_fit-1], y = corresponding admissions.\n   c. steps_ahead = round(gap_days / 7) (should be 2 for 14-day gap).\n   d. prediction = intercept + slope * (n_fit - 1 + steps_ahead).\n   e. Fallback: if slope is non-finite or n_fit < 2, prediction = float(series.iloc[-1]).\n5. If gap_days > 21 (long-lag):\n   a. target_month = target_end_date.month, target_day = target_end_date.day.\n   b. For each year present in series.index.year (unique), find the observation in that year whose date is closest to (year, target_month, target_day). Collect those values.\n   c. If at least 1 value found: prediction = median of collected values.\n   d. If 0 values found: prediction = float(series.iloc[-1]) (fallback).\n6. prediction = max(0.0, prediction). If not finite, set to 0.\n7. Write {\"prediction\": prediction} to ./working/prediction.json.\n\nRequired inputs: ./input/history.csv, ./input/task.json. Uses numpy for linear fit (np.polyfit or manual least squares). Fallbacks: empty series→0; n_fit<2→last obs; no seasonal matches→last obs; non-finite→0.", "rationale": "In the short_lag fixed input, recent values 2→1→5→12→27→34 show clear upward acceleration typical of flu onset. Pure persistence (34) would under-predict the target week. A trend-aware method should extrapolate above 34. For long-lag, the single 52-week analogue (72 at 2023-11-18) is one data point; a multi-year median would be more stable if additional years are available in longer histories (up to 138 rows ≈ 2.6 years).", "title": "Holt linear-trend extrapolation for short-lag, multi-year seasonal median for long-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "prediction exceeds 34 (the last observation on 2024-11-09), reflecting the captured upward trend in recent values 12→27→34 with positive slope extrapolation"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 298.01907835480296. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-adaptive persistence-seasonal blend for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Compute persistence = last observation in the series.
  2. Compute seasonal_naive using the 52-week analogue with multiplicative level adjustment:
     - Find the observation closest to (target_end_date - 364 days); call its value A.
     - recent_mean = mean of the last 4 observations.
     - base_mean = mean of up to 4 observations ending at the analogue date.
     - ratio = recent_mean / base_mean (clipped to [0.1, 10]).
     - seasonal_naive = A * ratio.
  3. Compute gap_days = (target_end_date - last_observation_date).days.
  4. If gap_days <= 21: prediction = 0.85 * persistence + 0.15 * seasonal_naive.
     If gap_days > 21: prediction = 0.30 * persistence + 0.70 * seasonal_naive.
  5. Clip to max(0, prediction).

Rationale: The persistence baseline (MAE 275) far outperforms the seasonal naive parent
(MAE 427) because for the 28 short-lag origins the last observation is a strong predictor.
Blending with weights conditioned on the data gap recovers most of persistence's advantage
on short-lag origins while retaining seasonal information where the last observation is
4-6 months stale.

Fallbacks:
  - If series is empty, prediction = 0.
  - If seasonal_naive is non-finite, set it to persistence before blending.
  - If base_mean is 0 or fewer than 2 base observations, ratio = 1.0.
  - If the 52-week analogue is not within ±7 days, fall back to annual analogue.
  - If fewer than 52 observations, use the annual analogue directly.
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


def compute_seasonal_naive(series, target_end_date):
    """Compute the seasonal naive forecast using 52-week analogue with multiplicative ratio."""
    if len(series) < 52:
        # Insufficient data for a full seasonal cycle; use annual analogue directly
        analogue_date = target_end_date - pd.Timedelta(days=365)
        val, _ = find_closest(series, analogue_date)
        return val if val is not None else 0.0

    # Main mechanism: 52-week analogue with multiplicative level adjustment
    analogue_date = target_end_date - pd.Timedelta(days=364)
    A, idx_a = find_closest(series, analogue_date)

    # Check if the closest observation is within ±7 days of analogue_date
    if idx_a >= 0 and abs((series.index[idx_a] - analogue_date).days) > 7:
        # Fall back to annual analogue (target - 365 days)
        analogue_date = target_end_date - pd.Timedelta(days=365)
        A, idx_a = find_closest(series, analogue_date)

    if A is None:
        return 0.0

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

    return A * ratio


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
        # Persistence: last observation in the series
        persistence = float(series.iloc[-1])

        # Seasonal naive using the parent's mechanism
        seasonal_naive = compute_seasonal_naive(series, target_end_date)

        # If seasonal_naive is non-finite, set it to persistence before blending
        if not np.isfinite(seasonal_naive):
            seasonal_naive = persistence

        # Compute gap in days between last observation and target
        gap_days = (target_end_date - series.index[-1]).days

        # Blend based on gap
        if gap_days <= 21:
            prediction = 0.85 * persistence + 0.15 * seasonal_naive
        else:
            prediction = 0.30 * persistence + 0.70 * seasonal_naive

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
