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

sample_id: n089. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n043-d001", "hypothesis": "For long-lag origins, the most recent year's value at the target calendar position (52-week analogue) is a better predictor than the unweighted multi-year median because it reflects the most recent seasonal amplitude. Older seasons may have different magnitudes that dilute the estimate. Using the 52-week analogue as the primary estimate with the median as fallback should reduce error on the 7 long-lag origins.", "implementation_instructions": "Load history.csv and task.json. Compute gap_days. If gap_days <= 21: use persistence (last observation). If gap_days > 21: compute target_52w = target_end_date - 364 days. Find the observation in the series closest to target_52w. If found within ±21 days, use that observation's value as the prediction. Otherwise, fall back to the existing multi-year seasonal median (same logic as parent's long_lag_forecast). If no values found in fallback either, use last observation. Clip to max(0, prediction); if non-finite, set to 0. Write to ./working/prediction.json.", "rationale": "In the long_lag case, the 52-week-prior observation (2023-11-18, value 72) is the most direct seasonal analogue for target 2024-11-16. The parent's unweighted median across all years could be pulled by older, more extreme seasons (e.g., a severe 2022-23 flu season), biasing the estimate away from the current season's expected level.", "title": "52-week analogue primary for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "prediction equals 72 (the 52-week analogue at 2023-11-18, which is 2 days from the exact 52-week-prior date 2023-11-16)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 289.8450340136054. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Holt linear-trend extrapolation for short-lag, multi-year seasonal median for long-lag.

Mechanism:
  1. Load history.csv, parse dates, sort. Load task.json for target_end_date.
  2. Compute gap_days = (target_end_date - last_observation_date).days.
  3. If gap_days <= 21 (short-lag):
     - Take the last min(6, len(series)) observations.
     - Fit a simple linear regression x=[0,1,...,n-1], y=admissions.
     - steps_ahead = round(gap_days / 7).
     - prediction = intercept + slope * (n_fit - 1 + steps_ahead).
     - Fallback: if slope non-finite or n_fit < 2, use last observation.
  4. If gap_days > 21 (long-lag):
     - For each unique year in the series, find the observation closest to
       (year, target_month, target_day). Include only if within ±35 days.
     - prediction = median of collected values.
     - Fallback: if no values found, use last observation.
  5. Clip to max(0, prediction). If non-finite, set to 0.

Rationale: For short-lag origins during seasonal transitions, a linear trend fit
captures momentum that pure persistence misses (e.g., flu onset shows accelerating
growth). For long-lag origins, the median of all available observations at the same
calendar position across years is more robust than a single 52-week analogue.

Deviation from direction: Added a ±35-day tolerance for the seasonal median to avoid
including observations that are far from the target calendar position (e.g., if the
series ends in April but the target is in October, the April observation is not a
valid seasonal analogue for that year).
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


def short_lag_forecast(series, gap_days):
    """Linear trend extrapolation using last n_fit observations."""
    n_fit = min(6, len(series))
    if n_fit < 2:
        return float(series.iloc[-1])

    y = series.iloc[-n_fit:].values.astype(float)
    x = np.arange(n_fit, dtype=float)

    # Manual least squares via np.polyfit (degree 1)
    slope, intercept = np.polyfit(x, y, 1)

    if not np.isfinite(slope) or not np.isfinite(intercept):
        return float(series.iloc[-1])

    steps_ahead = round(gap_days / 7)
    prediction_x = (n_fit - 1) + steps_ahead
    prediction = intercept + slope * prediction_x

    return prediction


def long_lag_forecast(series, target_end_date):
    """Multi-year seasonal median: median of observations at same calendar position."""
    target_month = target_end_date.month
    target_day = target_end_date.day

    values = []
    for year in sorted(set(series.index.year)):
        try:
            target_in_year = pd.Timestamp(year=year, month=target_month, day=target_day)
        except ValueError:
            # Handle edge cases like Feb 29 in non-leap years
            continue

        if len(series) == 0:
            continue

        idx = series.index.get_indexer([target_in_year], method="nearest")[0]
        if idx >= 0:
            obs_date = series.index[idx]
            if abs((obs_date - target_in_year).days) <= 35:
                values.append(float(series.iloc[idx]))

    if len(values) == 0:
        return float(series.iloc[-1])

    return float(np.median(values))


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
        gap_days = (target_end_date - series.index[-1]).days

        if gap_days <= 21:
            prediction = short_lag_forecast(series, gap_days)
        else:
            prediction = long_lag_forecast(series, target_end_date)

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
