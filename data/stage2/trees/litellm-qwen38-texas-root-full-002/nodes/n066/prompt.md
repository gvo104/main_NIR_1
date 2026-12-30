# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n066. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n032-d000", "hypothesis": "The ratio of recent admissions to their prior-year counterparts captures year-over-year intensity shifts. Multiplying the prior-year target value by this ratio adapts the seasonal forecast to whether the current season is running hotter or cooler than last year. Expected to improve MAE on short-lag origins where recent data is available and the seasonal level has shifted.", "implementation_instructions": "1. Read task.json (target_end_date) and history.csv (date, admissions). Sort by date. Filter to date <= target_end_date.\n2. Compute prior_year_target = target_end_date - 365 days.\n3. Find prior-year target value: median of admissions for observations within ±14 days of prior_year_target. If none found, fallback to median of last min(12, n) observations.\n4. Compute ratio: take the last min(8, n) observations. For each, compute its prior-year date (obs_date - 365). Find the observation within ±7 days of that prior-year date. If found and its admissions > 0, record ratio = current_admissions / prior_year_admissions.\n5. If at least 3 valid ratios exist: forecast = prior_year_target_value * median(ratios).\n6. Fallback: if fewer than 3 valid ratios, forecast = prior_year_target_value (plain seasonal naive).\n7. If prior_year_target_value was unavailable (no obs in ±14 days), use median of last min(12,n) observations as the base, and if ratios are available, multiply by median ratio; otherwise just use the median.\n8. Ensure prediction is finite and >= 0 (clip to 0 if negative). Write to ./working/prediction.json.", "rationale": "The parent uses the absolute prior-year value directly, discarding information about whether the current season's level differs from last year. In the short_lag case, recent admissions (182 on 2024-11-09) are far below prior-year levels (534 on 2023-11-25), indicating a much weaker season. The parent would forecast ~500+ while the true level is likely much lower.", "title": "Seasonal ratio (multiplicative YoY adjustment)", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"], "expected": "Forecast is less than 400. Recent admissions (182, 95, 63) are far below prior-year levels (534 on 2023-11-25, 427 on 2023-11-11), so the median ratio is well below 1, pulling the forecast down from the prior-year target value (~480) to roughly 100-250."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 456.684232693221. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Distance-weighted seasonal reference forecast for weekly Texas influenza hospital admissions.

Mechanism: Compute the prior-year target date (target_end_date - 365 days).
Find all observations whose date falls within ±14 days of this prior-year target.
For each observation in the neighborhood, compute an exponential proximity weight:
    weight = exp(-distance_days / 7.0)
where distance_days is the absolute difference in days between the observation
date and the prior-year target date. The forecast is the weighted average of
admissions using these weights.

This improves over a flat median by giving more importance to observations
closer to the target date, which is beneficial when the seasonal curve is steep
(rising or falling) within the ±14-day window.

Fallback: If no observations fall within ±14 days of the prior-year target,
use the median of the last min(12, n) observations.

Applicability: Works for all forecast origins (both short-lag and long-lag).
The seasonal naive approach leverages the recurring annual pattern in influenza
hospitalizations, which is more reliable than trend extrapolation for this domain.

Deviation from parent: Replaces the flat median of neighborhood observations
with an exponential distance-weighted average, so that observations closer to
the prior-year target date contribute more to the forecast.
"""

import json
import math
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to observations available by target_end_date
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Compute prior-year target date
        prior_year_target = target_end_date - pd.Timedelta(days=365)

        # Find all observations within ±14 days of prior_year_target
        date_diffs = (df["date"] - prior_year_target).abs()
        mask = date_diffs <= pd.Timedelta(days=14)
        W = df[mask].copy()

        if len(W) >= 1:
            # Main mechanism: exponential distance-weighted average
            # Compute distance in days for each observation in the window
            distances = (
                W["date"] - prior_year_target
            ).abs().dt.total_seconds() / 86400.0
            weights = np.exp(-distances / 7.0)

            # Weighted average
            total_weight = weights.sum()
            if total_weight > 0:
                prediction = float(
                    np.dot(weights, W["admissions"].values) / total_weight
                )
            else:
                prediction = float(W["admissions"].median())
        else:
            # Fallback: median of last min(12, n) observations
            k = min(12, n)
            prediction = float(df["admissions"].iloc[-k:].median())

    # Final safety: ensure finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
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
