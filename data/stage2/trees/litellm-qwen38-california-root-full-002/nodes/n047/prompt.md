# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n047. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n022-d001", "hypothesis": "When the current season's recent level differs substantially from the same period last year, the raw 52-week analogue is biased. Scaling by a capped seasonal ratio (current_median / last_year_same_period_median) corrects for inter-seasonal intensity variation, improving forecasts on the 7 long-lag origins where the gap is 161-203 days.", "implementation_instructions": "1. Read task.json and history.csv as in parent. 2. Compute gap. 3. If gap > 14 (long-lag branch): (a) Compute 52-week analogue as in parent (closest date within 14 days of target-364; fallbacks: ISO-week median, seasonal median, overall median). (b) Compute seasonal ratio: take last min(6,len) rows of history; for each, compute its date minus 364 days; find all history rows within ±7 days of those shifted dates; compute ratio = median(last_6_admissions) / median(matched_last_year_admissions). (c) If matched_last_year_admissions is empty or its median is 0: ratio = 1.0 (no adjustment). (d) Cap ratio at [0.7, 1.5]. (e) forecast = analogue * ratio. 4. If gap <= 14: use parent's damped trend logic unchanged. 5. Clamp to >= 0, ensure finite. Fallback: if history has < 3 rows, use overall median.", "rationale": "In the long_lag fixed input, the last 6 observations (175,181,150,178,154,151; median≈164.5) are in March-April 2024, while the same period last year (2023-04-29) shows only 26 admissions. The 52-week analogue for target 2024-11-16 is 2023-11-18=360. The current season is clearly much stronger than last year, suggesting the true November value exceeds 360.", "title": "Seasonal ratio scaling for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-03-30", "2024-04-06", "2024-04-13"], "expected": "The seasonal ratio (median of last 6 ≈ 164.5 divided by median of same-period-last-year which includes 2023-04-29=26) far exceeds the 1.5 cap, so the forecast = 360 * 1.5 = 540, which is higher than the parent's unadjusted 360."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 464.15902040816326. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Damped bidirectional OLS trend for short-lag origins with 52-week seasonal
analogue fallback for weekly California influenza hospital admissions.

Mechanism:
- If the latest released observation is within 14 days of target_end_date (gap <= 14):
  - Take the last min(6, len(history)) rows.
  - If fewer than 3 rows, use the last value (persistence fallback).
  - Fit OLS linear regression with x = 0..n-1 (week indices) and y = admissions.
  - If R² >= 0.2 (any slope sign): forecast = intercept + 0.8 * slope * target_x,
    where target_x = n + gap//7 - 1. Clamp to >= 0.
  - If R² < 0.2: forecast = last value (persistence).
- If gap > 14: use 52-week seasonal analogue logic (closest date, ISO week match,
  seasonal median, overall median fallbacks).

Deviation from parent: The parent only extrapolates when slope > 0. This version
allows negative slopes as well, but applies a 0.8 damping factor to the slope in
all cases. This reduces overestimation on post-peak (declining) origins where
persistence would overestimate by the amount of decline over the forecast horizon,
and slightly reduces overshoot on rising origins by tempering the extrapolation.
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
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    history = pd.read_csv("./input/history.csv")
    history["date"] = pd.to_datetime(history["date"])
    history = history.sort_values("date").reset_index(drop=True)

    # Keep only rows on or before issue_date (safety filter)
    history = history[history["date"] <= pd.Timestamp(issue_date)].reset_index(
        drop=True
    )

    # If history is empty, write zero and exit
    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    # Compute gap between latest observation and target
    latest_date = history["date"].iloc[-1]
    gap = (target_end_date - latest_date.to_pydatetime()).days

    if gap <= 14:
        # Damped bidirectional trend branch
        n_recent = min(6, len(history))
        recent = history.tail(n_recent).reset_index(drop=True)

        if n_recent < 3:
            # Persistence fallback: not enough data for a meaningful trend
            forecast = float(recent["admissions"].iloc[-1])
        else:
            y = recent["admissions"].values.astype(float)
            x = np.arange(n_recent, dtype=float)

            # OLS linear regression via numpy polyfit
            slope, intercept = np.polyfit(x, y, 1)

            # Compute R²
            y_hat = intercept + slope * x
            ss_res = np.sum((y - y_hat) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)

            if ss_tot > 0:
                r_squared = 1.0 - ss_res / ss_tot
            else:
                r_squared = 0.0

            if r_squared >= 0.2:
                # Damped trend extrapolation (works for both positive and negative slopes)
                weeks_ahead = gap // 7
                target_x = n_recent + weeks_ahead - 1
                forecast = intercept + 0.8 * slope * target_x
            else:
                # Persistence fallback: trend not significant
                forecast = float(y[-1])
    else:
        # Seasonal analogue branch (parent logic unchanged)
        analogue_date = target_end_date - timedelta(days=364)
        analogue_ts = pd.Timestamp(analogue_date)

        # Find the row closest to the analogue date
        history["dist_days"] = (history["date"] - analogue_ts).abs().dt.days

        min_dist_idx = history["dist_days"].idxmin()
        min_dist = int(history.loc[min_dist_idx, "dist_days"])

        if min_dist <= 14:
            # Primary mechanism: direct 52-week analogue (tolerance up to 14 days)
            forecast = float(history.loc[min_dist_idx, "admissions"])
        else:
            # Fallback 1: ISO week match in the analogue's ISO year
            iso_year, iso_week, _ = analogue_date.isocalendar()
            iso_cal = history["date"].dt.isocalendar()
            mask = (iso_cal["year"] == iso_year) & (iso_cal["week"] == iso_week)
            candidates = history.loc[mask, "admissions"]

            if len(candidates) > 0:
                forecast = float(candidates.median())
            else:
                # Fallback 2: median of Nov 1 – Jan 31 in the analogue's calendar year
                year = analogue_date.year
                nov_start = pd.Timestamp(year=year, month=11, day=1)
                jan_end = pd.Timestamp(year=year + 1, month=1, day=31)
                mask2 = (history["date"] >= nov_start) & (history["date"] <= jan_end)
                candidates2 = history.loc[mask2, "admissions"]

                if len(candidates2) > 0:
                    forecast = float(candidates2.median())
                else:
                    # Fallback 3: overall median
                    forecast = float(history["admissions"].median())

    # Ensure nonnegative and finite
    if not np.isfinite(forecast):
        forecast = 0.0
    forecast = max(0.0, float(forecast))

    # Write output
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
