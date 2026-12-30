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

sample_id: n021. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n009-d001", "hypothesis": "When recent admissions show a clear directional trend (e.g., accelerating into flu season), a one-step linear extrapolation from the last 4 observations captures momentum that both persistence and ratio-based seasonal naive discard. Blending this trend estimate with persistence for short-lag origins and with the seasonal analogue for long-lag origins should improve MAE by reducing systematic under- or over-forecast during seasonal transitions.", "implementation_instructions": "1. Load history.csv and task.json. 2. Let n = len(series). Take last min(4, n) observations; assign x = 0,1,...,k-1 where k is the count. 3. Fit OLS (numpy polyfit degree 1) to get slope and intercept. 4. trend_pred = intercept + slope * k (one step beyond last x). Clip to max(0, trend_pred). 5. persistence = series.iloc[-1]. 6. seasonal_naive: same as parent (52-week analogue * clipped ratio). 7. gap_days = (target_end_date - series.index[-1]).days. 8. If gap_days <= 21: prediction = 0.6 * trend_pred + 0.4 * persistence. 9. If gap_days > 21: prediction = 0.5 * trend_pred + 0.5 * seasonal_naive. 10. Fallback: if k < 2, set trend_pred = persistence. If any component non-finite, replace with persistence. Final clip to max(0, prediction).", "rationale": "In the short_lag fixed input, the last 6 values are 2, 1, 5, 12, 27, 34 showing strong acceleration. A linear fit to the last 4 (5, 12, 27, 34) yields slope≈10.2/week, extrapolating to ~45 for the target week—above both persistence (34) and likely above the parent's ratio-adjusted seasonal value, better matching the accelerating entry into flu season.", "title": "Short-window trend extrapolation with seasonal fallback", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "last-4 values (5,12,27,34) give slope≈10.2, trend_pred≈45; gap=14 so short-lag branch: prediction = 0.6*45+0.4*34 ≈ 40.6, which must be strictly greater than 34 (persistence) confirming the upward trend is captured"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 426.7871521069123. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal Naive with Multiplicative Level Adjustment for weekly Illinois influenza
hospital admissions.

Mechanism:
  1. Compute the 52-week-prior analogue date (target_end_date - 364 days).
  2. Find the observation closest to that date; call its value A.
  3. Compute recent_mean = mean of the last 4 observations.
  4. Compute base_mean = mean of up to 4 observations ending at the analogue date.
  5. ratio = recent_mean / base_mean (clipped to [0.1, 10] for robustness).
  6. prediction = A * ratio.

Rationale: Unlike Holt-Winters which fits a smooth seasonal curve from <3 cycles,
this uses the actual observed value at the matching calendar position, preserving
the true seasonal shape. The multiplicative ratio adjusts for year-over-year
intensity changes in recent activity.

Fallbacks:
  - If the 52-week analogue is not within ±7 days, fall back to the annual
    analogue (target_end_date - 365 days).
  - If fewer than 52 observations, use the annual analogue directly.
  - If base_mean is 0 or fewer than 2 base observations, set ratio = 1.0.
  - If prediction is non-finite or negative, clip to 0.

Deviation from plan: Added ratio clipping to [0.1, 10] as a robustness measure
against extreme ratios when base_mean is very small (e.g., off-season weeks with
near-zero admissions). This does not change the core mechanism.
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


def annual_analogue(series, target_end_date):
    """Return the observation closest in date to (target_end_date - 365 days)."""
    analogue_date = target_end_date - pd.Timedelta(days=365)
    val, _ = find_closest(series, analogue_date)
    return val if val is not None else 0.0


def main():
    # Load task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Load history
    series = load_history("./input/history.csv")

    if len(series) < 52:
        # Insufficient data for a full seasonal cycle; use annual analogue directly
        prediction = annual_analogue(series, target_end_date)
    else:
        # Main mechanism: 52-week analogue with multiplicative level adjustment
        analogue_date = target_end_date - pd.Timedelta(days=364)
        A, idx_a = find_closest(series, analogue_date)

        # Check if the closest observation is within ±7 days of analogue_date
        if idx_a >= 0 and abs((series.index[idx_a] - analogue_date).days) > 7:
            # Fall back to annual analogue (target - 365 days)
            analogue_date = target_end_date - pd.Timedelta(days=365)
            A, idx_a = find_closest(series, analogue_date)

        if A is None:
            prediction = 0.0
        else:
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
