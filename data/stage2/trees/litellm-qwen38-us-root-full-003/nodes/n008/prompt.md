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

sample_id: n008. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n003-d000", "hypothesis": "For the 28 short-lag origins (target_lag_days=14), a linear trend fitted to the last 6 weekly observations and extrapolated 2 weeks ahead captures the seasonal acceleration/deceleration that the parent's distant seasonal analogue misses. This should reduce MAE on the majority of origins by using the most informative recent signal. For long-lag origins, the parent's seasonal mean is retained as a fallback since recent observations are too stale to extrapolate from.", "implementation_instructions": "1. Read task.json to get target_end_date. Read history.csv and sort by date. 2. Compute target_lag_days = (target_end_date - last_obs_date).days. 3. If target_lag_days <= 21 (short-lag branch): take the last min(6, len(df)) observations. Assign x = week offset from last observation (0, -1, -2, ...). Fit y = a + b*x via numpy.polyfit(x, y, 1). Extrapolate to x = target_lag_days / 7.0. Clip forecast to max(0, predicted). Fallback: if fewer than 3 observations, use the last observation value. 4. If target_lag_days > 21 (long-lag branch): use the parent's seasonal mean algorithm (anchor at target_end_date - 364*k, collect matches within 4 days, average them). Fallback: 1 match use it; 0 matches use median of history. 5. Ensure forecast is finite and nonnegative. Write to ./working/prediction.json.", "rationale": "The parent (MAE 12079) is nearly 2x worse than the persistence baseline (MAE 6333), indicating it discards the most predictive signal: the recent level and trend. For 28/35 origins the last observation is only 14 days before the target, making recent observations far more informative than a same-calendar-week value from 52+ weeks prior.", "title": "Linear trend extrapolation with lag-based switching", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "target_lag_days=14 triggers the short-lag linear trend branch; forecast is the linear extrapolation of the last 6 points (287,261,548,1070,1440,2516) to 2 weeks ahead, yielding a value between 2500 and 3500"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 12079.371428571429. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-year Seasonal Mean: same calendar week across all available years.

Mechanism:
  For k = 1, 2, 3, ...:
    anchor_k = target_end_date - 364*k days (preserves Saturday alignment)
    Find the observation in history closest to anchor_k within ±4 days.
    Collect the admission value if found.
  Stop when anchor_k falls before the first date in history.
  Forecast = mean of all collected values.

Fallbacks:
  - 1 match: use that single value (reduces to annual analogue).
  - 0 matches: use overall median of history.

Applicability:
  Provides a robust seasonal baseline by averaging the same calendar week
  across years, smoothing year-to-year magnitude variation. Most useful when
  the current season's trajectory is uncertain (long lag) or when a single
  analogue may be atypical.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        forecast = 0.0
    else:
        first_date = df["date"].iloc[0]

        # Multi-year seasonal mean: collect same-week values from prior years
        matches = []
        k = 1
        while True:
            anchor = target_end_date - timedelta(days=364 * k)
            anchor_ts = pd.Timestamp(anchor)

            # Stop when anchor is before the first available observation
            if anchor_ts < first_date:
                break

            # Find the observation closest to the anchor
            diffs = (df["date"] - anchor_ts).abs()
            closest_idx = diffs.idxmin()
            diff_days = diffs.iloc[closest_idx].days

            if diff_days <= 4:
                matches.append(float(df["admissions"].iloc[closest_idx]))

            k += 1

        # Determine forecast based on number of matches
        if len(matches) >= 2:
            forecast = float(np.mean(matches))
        elif len(matches) == 1:
            forecast = float(matches[0])
        else:
            forecast = float(df["admissions"].median())

    # Ensure finite and nonnegative
    forecast = max(0.0, forecast)
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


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
