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

sample_id: n025. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n011-d001", "hypothesis": "For long-lag origins, the single observation closest to the 52-week-ago anchor is more accurate than the mean of a ±14-day window because the influenza peak is sharp and averaging includes off-peak values that bias the estimate downward or upward depending on window placement.", "implementation_instructions": "Read task.json and history.csv. Compute target_lag_days. If target_lag_days <= 28: prediction = float(df['admissions'].iloc[-1]) (persistence). If target_lag_days > 28: compute anchor = target_end_date - timedelta(days=364). Find the row in df whose date is closest to anchor (minimum absolute day difference). prediction = that row's admissions value. Fallback: if df is empty, prediction = 0.0. If len(df) < 53, use day-of-year matching with ±14 day tolerance and select the single closest match; if no match, use overall mean. Enforce nonnegative and finite.", "rationale": "n011 widened the seasonal window from a single point to ±14 days, yet produced essentially no improvement over n004 (MAE 781.02 vs 781.01). This suggests the wider window is not helping and may be diluting the peak signal by including rising or falling weeks adjacent to the anchor.", "title": "Single-point seasonal anchor for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20"], "expected": "prediction equals 360, the admissions value at 2023-11-18 which is the observation closest to the seasonal anchor (2024-11-16 minus 364 days)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 781.0242857142857. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Wider seasonal window for long-lag origins.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observation_date).days.
- If target_lag_days <= 28 (short-lag): prediction = mean of the last 4 admissions
  values (persistence of current season level).
- If target_lag_days > 28 (long-lag): compute anchor = target_end_date - 364 days.
  Select all rows where |date - anchor| <= 14 days.
  - If 1 or more rows selected: prediction = mean of their admissions.
  - If 0 rows: fall back to nearest single row to anchor.
  - If fewer than 53 total rows: use day-of-year matching with ±10 day tolerance.
  - Final fallback: overall mean of admissions.

Applicability: For long-lag origins where the last observation is far from the target,
averaging a small window around the seasonal anchor reduces variance from a single
noisy week. For short-lag origins, the recent level is the dominant signal.

Deviation from parent: The long-lag branch now averages all observations within
±14 days of the 52-week-ago anchor instead of using only the single closest row.
This implements the planner direction n004-d001 hypothesis that a wider window
produces a more stable seasonal predictor.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute lag between last observation and target
    last_obs_date = df["date"].iloc[-1]
    target_lag_days = (target_end_date - last_obs_date).days

    if target_lag_days <= 28:
        # Short-lag branch: mean of last 4 admissions
        n_recent = min(4, len(df))
        prediction = float(df["admissions"].iloc[-n_recent:].mean())
    else:
        # Long-lag branch: wider seasonal window around 52-week-ago anchor
        anchor = target_end_date - timedelta(days=364)

        if len(df) >= 53:
            # Select rows within ±14 days of anchor
            date_diff_days = (df["date"] - anchor).dt.days.abs()
            mask = date_diff_days <= 14
            selected = df[mask]

            if len(selected) >= 1:
                prediction = float(selected["admissions"].mean())
            else:
                # No rows within ±14 days: fall back to nearest single row
                closest_idx = date_diff_days.idxmin()
                prediction = float(df.loc[closest_idx, "admissions"])
        else:
            # Fallback for short history: day-of-year matching with ±10 day tolerance
            target_doy = target_end_date.dayofyear
            df_doy = df["date"].dt.dayofyear
            doy_diff = (df_doy - target_doy).abs()
            doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

            mask = doy_diff_wrapped <= 10
            if mask.sum() > 0:
                prediction = float(df.loc[mask, "admissions"].mean())
            else:
                prediction = float(df["admissions"].mean())

    # Enforce nonnegative and finite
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
