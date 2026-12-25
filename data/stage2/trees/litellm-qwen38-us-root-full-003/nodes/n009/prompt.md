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
{"direction_id": "n003-d001", "hypothesis": "A recency-weighted average of the most recent observations (exponential decay, half-life 4 weeks) provides a robust level estimate that outperforms both pure persistence and distant seasonal analogues. It naturally adapts: for short-lag origins the most recent points dominate; for long-lag origins it still reflects the last observed level rather than an uncertain seasonal analogue. No lag-based switching needed.", "implementation_instructions": "1. Read task.json and history.csv. Sort by date. 2. Take the last N = min(12, len(df)) observations. 3. Assign exponential weights: w_i = 0.5 ** (i / half_life) where i is the number of weeks from the most recent observation (i=0 for most recent, i=1 for one week prior, etc.) and half_life = 4.0. 4. forecast = sum(w_i * y_i) / sum(w_i). 5. Clip to max(0, forecast). 6. Fallback: if len(df) == 0, forecast = 0. If len(df) == 1, forecast = that single value. 7. Ensure finite and nonnegative. Write to ./working/prediction.json. No external inputs beyond the standard history.csv and task.json.", "rationale": "The parent's seasonal mean averages values from 52+ weeks prior, which for short-lag origins are in a completely different phase of the season (e.g., comparing a November peak to a November peak from last year while ignoring that this year's epidemic is still rapidly rising). The recent observations contain the most current information about where the series is heading.", "title": "Exponentially weighted recent average (uniform across lags)", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "forecast is a recency-weighted average of the last 6 observations (5911,5445,4951,3957,2860,2337) with half-life 4 weeks, yielding a value between 3000 and 4500, closer to the recent low values due to the declining trend"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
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
