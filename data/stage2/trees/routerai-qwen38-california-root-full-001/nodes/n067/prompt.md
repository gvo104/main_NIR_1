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

sample_id: n067. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n032-d001", "hypothesis": "For long-lag origins the last observation is from a different season (e.g., spring tail vs. winter target), so an additive blend between them is mechanistically mismatched. A multiplicative ratio (current-season level divided by prior-year level at the same calendar position) captures relative seasonal intensity and, when clamped to [0.5, 2.0], prevents the extreme ratios that made n006/n015 perform poorly while still adjusting the prior-year target for year-over-year intensity changes.", "implementation_instructions": "Read task.json for target_end_date and history.csv. Sort by date. Compute lag_days = (target_end_date - last_observed_date).days. If lag_days <= 28: prediction = median of last min(2, n) admissions (persistence, same as direction 1). If lag_days > 28: (1) Find prior-year target: prior_date = target_end_date - 364 days; find nearest observation within 14 days; if not found, fall back to persistence. (2) Compute ratio: take the last min(8, n) observations; for each, find the prior-year observation at the same calendar position (date - 364 days, within 14 days); where both exist and prior value > 0, compute ratio_i = current_i / prior_i; if at least one valid ratio exists, scale = clip(median(ratios), 0.5, 2.0); if no valid ratios, scale = 1.0. (3) prediction = scale * prior_year_target_value. Clamp to max(0, prediction). If history is empty, prediction = 0.0. Write to ./working/prediction.json.", "rationale": "In the long_lag case, the last observation (2024-04-27, value 151) is from late spring while the target (2024-11-16) is in winter; the prior-year winter value is 360 (2023-11-18). The parent's 0.7*151 + 0.3*360 = 213.7 sits between two values from different seasons. A clamped ratio applied multiplicatively to the prior-year target stays anchored to the seasonal baseline while allowing moderate adjustment.", "title": "Clamped multiplicative seasonal ratio for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-20", "2024-04-27"], "expected": "lag_days = 203 > 28, so long-lag branch. Prior-year target 2023-11-18 (value 360) is found within 14 days. At least one ratio pair exists (e.g., 2024-04-27 vs 2023-04-29: 151/26). Scale is clipped to [0.5, 2.0]. Prediction = scale * 360, which lies in [180, 720]."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 583.8357142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Two-week recency-prior shrinkage for weekly CA influenza hospital admissions.

Mechanism:
- Read task.json for target_end_date and history.csv for observations.
- Compute lag_days = (target_end_date - last_observed_date).days.
- recent_level = median of the last min(2, n) admissions (captures current season level).
- prior_level = admissions value from the nearest observation within 14 days of
  (target_end_date - 364 days); if no such observation exists, fall back to recent_level.
- Blend weight w = 0.9 if lag_days <= 28 (short lag, trust recent more),
  else w = 0.7 (long lag, give more weight to prior-year seasonal signal).
- prediction = w * recent_level + (1 - w) * prior_level.

Applicability:
- Short-lag origins (<=28 days): the recent level is a strong anchor since the
  season is ongoing; the prior-year value adds seasonal context.
- Long-lag origins (>28 days): the last observation may be from a very different
  part of the season (e.g., spring when target is winter). The prior-year same-week
  value provides a seasonal baseline, while the recent level prevents the forecast
  from being dominated by a potentially mismatched prior-year value.

This approach avoids the parent's ratio-based extrapolation which can produce
values far outside the range of available evidence. The weighted blend is bounded
between the two inputs, guaranteeing the forecast stays within a reasonable range.

Deviation from planner: None. The implementation follows the specified formula exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_date).days

        # Recent level: median of last min(2, n) admissions
        recent_count = min(2, n)
        recent_level = float(df["admissions"].iloc[-recent_count:].median())

        # Prior-year same-week value
        prior_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - prior_date).abs()
        min_diff_pos = int(date_diffs.values.argmin())
        min_diff = date_diffs.iloc[min_diff_pos]

        if min_diff <= pd.Timedelta(days=14):
            prior_level = float(df["admissions"].iloc[min_diff_pos])
        else:
            prior_level = recent_level

        # Blend weight
        w = 0.9 if lag_days <= 28 else 0.7

        prediction = w * recent_level + (1.0 - w) * prior_level

    # Clamp to finite nonnegative
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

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
