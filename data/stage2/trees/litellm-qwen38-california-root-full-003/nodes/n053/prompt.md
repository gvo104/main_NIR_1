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

sample_id: n053. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n025-d001", "hypothesis": "For long-lag origins, averaging the same calendar week across all available years reduces variance from single-year outliers (e.g., an unusually mild or severe flu season). Expected modest MAE reduction on the 7 long-lag origins by smoothing year-to-year noise.", "implementation_instructions": "1. Read ./input/task.json for target_end_date; read ./input/history.csv, sort by date.\n2. If len(df)==0: prediction=0.0.\n3. Compute target_lag_days = (target_end_date - last_obs_date).days.\n4. If target_lag_days <= 28 (short-lag): prediction = float(last_obs) (persistence, same as parent).\n5. If target_lag_days > 28 (long-lag):\n   a. Compute target_month_day = (target_end_date.month, target_end_date.day).\n   b. For each row in df, compute calendar proximity: convert both to day-of-year, take min(|doy_diff|, 365-|doy_diff|). Select rows with proximity <= 7 days.\n   c. If count >= 2: prediction = mean of selected admissions.\n   d. If count == 1: prediction = that single value (same as parent).\n   e. If count == 0: fallback to day-of-year ±14 matching (parent's short-history fallback); if still none, use overall mean.\n6. Enforce prediction = max(0.0, prediction); if not finite set 0.0.\n7. Write {\"prediction\": prediction} to ./working/prediction.json.\nFallback: empty history → 0.0; no same-week match → day-of-year ±14 → overall mean.", "rationale": "The long_lag fixed input has 83 rows spanning 2022-10-01 to 2024-04-27, covering roughly 1.6 years. The target 2024-11-16 maps to 2023-11-18 (360) and 2022-11-19 (in history, ~7 weeks from start). The parent uses only the single closest point (360). Averaging across both years provides a more stable estimate when one year is atypical.", "title": "Long-lag multi-year same-week average", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "Enters long-lag branch (lag=203>28); finds 2023-11-18 (360) and a 2022 row near Nov 16 within ±7 days; prediction = mean of both values, which differs from the parent's single-point 360 unless the 2022 value also equals 360."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 516.0285714285715. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Single-point seasonal anchor for long-lag origins.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observation_date).days.
- If target_lag_days <= 28 (short-lag): prediction = last observation value (persistence).
- If target_lag_days > 28 (long-lag): compute anchor = target_end_date - 364 days.
  Find the single row whose date is closest to the anchor (minimum absolute day difference).
  prediction = that row's admissions value.
  - If len(df) < 53: use day-of-year matching with ±14 day tolerance, select the single
    closest match; if no match, use overall mean.
- Fallback: if df is empty, prediction = 0.0.
- Enforce nonnegative and finite.

Applicability: For long-lag origins where the last observation is far from the target,
the single observation closest to the 52-week-ago anchor captures the sharp influenza
peak signal without dilution from adjacent off-peak weeks. For short-lag origins, the
most recent observation is the dominant signal.

Deviation from parent: The long-lag branch now uses the single closest observation
to the seasonal anchor instead of averaging a ±14-day window. The parent's wider
window (n011) produced no improvement over n004 (MAE 781.02 vs 781.01), suggesting
the window dilutes the sharp influenza peak signal by including rising or falling
weeks adjacent to the anchor.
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

    # Fallback: empty history
    if len(df) == 0:
        prediction = 0.0
    else:
        # Compute lag between last observation and target
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28:
            # Short-lag branch: persistence (last value)
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag branch: single closest observation to 52-week-ago anchor
            anchor = target_end_date - timedelta(days=364)

            if len(df) >= 53:
                # Find the single row closest to anchor
                date_diff_days = (df["date"] - anchor).dt.days.abs()
                closest_idx = date_diff_days.idxmin()
                prediction = float(df.loc[closest_idx, "admissions"])
            else:
                # Fallback for short history: day-of-year matching with ±14 day tolerance
                target_doy = target_end_date.dayofyear
                df_doy = df["date"].dt.dayofyear
                doy_diff = (df_doy - target_doy).abs()
                doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

                mask = doy_diff_wrapped <= 14
                if mask.sum() > 0:
                    # Select the single closest match within the tolerance
                    closest_in_mask = doy_diff_wrapped[mask].idxmin()
                    prediction = float(df.loc[closest_in_mask, "admissions"])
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
