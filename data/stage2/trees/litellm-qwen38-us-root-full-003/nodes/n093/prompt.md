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

sample_id: n093. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n045-d001", "hypothesis": "For gap > 28 days, the latest observations are from a different season, so the target's seasonal state should come from the prior-year week nearest target_end_date. A small inverse-distance-weighted window around that prior-year anchor should reduce single-week noise on the 7 long-lag origins while preserving the parent's correct seasonal anchor.", "implementation_instructions": "Read task.json and history.csv, parse dates, sort, keep date <= issue_date and date < target_end_date. If empty, predict 0. Let y_last be the last row and gap=(target_end_date-last_date).days. If gap > 28: candidate=target_end_date-364d. Select rows within 7 days of candidate; if none, select within 14 days. If none, forecast=y_last. For selected rows, weight=1/(1+abs_days); if an exact match exists, multiply its weight by 4. forecast=sum(weight*admissions)/sum(weight). If sum(weight)==0 or nonfinite, forecast=y_last. If gap <= 28, preserve the parent short-lag blend: 0.6*y_last+0.4*prev_target if a row within 7 days of target_end_date-364d exists, else y_last. Clip to nonnegative finite and write prediction.json.", "rationale": "The long_lag case has last observation 2024-04-27=2337, target gap 203 days, and an available prior-year anchor 2023-11-18=3422, showing the current level is not same-season while the previous-year anchor is relevant.", "title": "Long-lag prior-year local weekly ensemble", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "long-lag branch; the previous-year candidate 2023-11-18 with admissions 3422 is found, so the y_last=2337 fallback is not used and prediction is finite nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5144.405714285715. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal blend of persistence and previous-year same-week.

Mechanism:
  1. Read task.json and history.csv. Parse dates, sort by date.
  2. Filter: keep rows with date <= issue_date and date < target_end_date.
  3. If no rows remain, forecast = 0.0.
  4. Let last_date, y_last = latest row in filtered history.
  5. Compute gap_days = (target_end_date - last_date).days.
  6. If gap_days > 28 (long-lag): use previous-year same-week (target_end_date - 364 days),
     with nearest-row search within 7 days, fallback to y_last.
  7. If gap_days <= 28 (short-lag): candidate = target_end_date - 364 days.
     Search for a row within 7 days of candidate in filtered history.
     If found: forecast = 0.6 * y_last + 0.4 * prev_year_val.
     If not found: forecast = y_last (pure persistence).
  8. Clip to max(0, forecast). Replace non-finite with 0.0.
  9. Write prediction.json.

Applicability:
  The short-lag branch now incorporates seasonal context from the previous year's
  same week, blended with the current level. This is expected to reduce MAE when
  the current season tracks a similar trajectory to last year, as the previous-year
  value captures the typical magnitude at this point in the flu season.

Control check:
  issue_date=2024-11-13, target_end_date=2024-11-23, last obs=2024-11-09 (2516).
  gap_days=14 <= 28, candidate=2024-11-23-364d=2023-11-25, admissions=4387.
  forecast = 0.6*2516 + 0.4*4387 = 1509.6 + 1754.8 = 3264.4.
  Expected prediction: approximately 3264.4.
"""

import json
import os

import numpy as np
import pandas as pd


def find_prev_year_value(df, candidate):
    """Find the admissions value nearest to candidate date within 7 days.

    Prefers smaller |day_diff|, then earlier date on ties.
    Returns None if no row found within 7 days.
    """
    # Check if candidate is exactly in the history
    mask_exact = df["date"] == candidate
    if mask_exact.any():
        return float(df.loc[mask_exact, "admissions"].iloc[0])

    # Search for nearest row within 7 days of candidate
    day_diffs = (df["date"] - candidate).dt.days
    within_7 = day_diffs.abs() <= 7
    if within_7.any():
        candidates = df[within_7].copy()
        candidates["abs_diff"] = (candidates["date"] - candidate).dt.days.abs()
        # Sort by abs_diff ascending, then by date ascending (earlier preferred)
        candidates = candidates.sort_values(
            ["abs_diff", "date"], ascending=[True, True]
        )
        return float(candidates["admissions"].iloc[0])

    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter: date <= issue_date and date < target_end_date
    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(
        drop=True
    )

    if len(df) == 0:
        forecast = 0.0
    else:
        last_date = df["date"].iloc[-1]
        y_last = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_date).days

        if gap_days > 28:
            # Long-gap branch: use previous year same-week
            candidate = target_end_date - pd.Timedelta(days=364)
            prev_year_val = find_prev_year_value(df, candidate)
            if prev_year_val is not None:
                forecast = prev_year_val
            else:
                # Fallback to y_last
                forecast = y_last
        else:
            # Short-lag branch: blend of persistence and previous-year same-week
            candidate = target_end_date - pd.Timedelta(days=364)
            prev_year_val = find_prev_year_value(df, candidate)
            if prev_year_val is not None:
                forecast = 0.6 * y_last + 0.4 * prev_year_val
            else:
                # Fallback to pure persistence
                forecast = y_last

    # Ensure finite and nonnegative
    forecast = max(0.0, float(forecast))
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
