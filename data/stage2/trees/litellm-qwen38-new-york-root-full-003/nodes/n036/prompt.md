# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n036. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n017-d000", "hypothesis": "When the prior-year epidemic was rising or falling at the target week, the single seasonal-analogue value understates or overstates the expected level 2 weeks later. Projecting the seasonal slope forward by half a week captures this and should reduce MAE on the 28 short-lag origins where the seasonal is in a trend phase.", "implementation_instructions": "Read history.csv and task.json as before. For gap_days <= 21: (1) Find seasonal_analogue = admissions at row closest to (target_end_date - 364d) within 21 days, ties to earlier date. If not found, forecast = last_obs. (2) Find earlier_seasonal = admissions at row closest to (target_end_date - 378d) within 21 days, ties to earlier date. (3) If earlier_seasonal found: seasonal_slope = seasonal_analogue - earlier_seasonal; adjusted_seasonal = max(0, seasonal_analogue + 0.5 * seasonal_slope); forecast = 0.5 * last_obs + 0.5 * adjusted_seasonal. (4) If earlier_seasonal not found: forecast = 0.5 * last_obs + 0.5 * seasonal_analogue (parent behavior). For gap_days > 21: retain parent logic unchanged. Fallback: if fewer than 2 rows in history, forecast = last_obs. Clip to nonnegative, ensure finite.", "rationale": "In the short_lag fixed input, the calendar rows show 2023-11-11: 88 and 2023-11-25: 178, a rise of 90 over 2 weeks. The parent uses 178 directly, ignoring that last year was still climbing and the true target-week value was likely higher than 178.", "title": "Seasonal trajectory projection for short lag", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2023-11-11", "2024-11-09"], "expected": "seasonal_slope = 178-88 = 90 > 0, adjusted_seasonal = 178+45 = 223, forecast = 0.5*55 + 0.5*223 = 139.0"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 294.67. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Off-season reset for long lags in weekly NY influenza hospital admissions forecasting.

Mechanism:
- Compute gap_days between last observation and target_end_date.
- If gap_days <= 120: retain parent logic unchanged (short/medium/long branches).
- If gap_days > 120: the latest observations are from a completed seasonal episode.
  Instead of blending with the recent mean (which overstates mid-winter targets),
  anchor the forecast to the prior-year value at the same week as the target.

  For gap_days > 120:
  - target_value: admissions at the row closest to (target_end_date - 364d) within 21 days,
    ties broken by earlier date.
  - base_value: admissions at the row closest to (last_date - 364d) within 21 days,
    ties broken by earlier date.
  - If both found: forecast = 0.85 * target_value + 0.15 * base_value
  - If only target_value: forecast = 0.95 * target_value + 0.05 * last_obs
  - If target_value not found: fallback to closest overall row to (target_end_date - 364d),
    else mean of last up to 3 admissions.

Rationale: When the gap exceeds 120 days, the recent observations are from a completed
seasonal episode (e.g., spring peak) and the target is in a different season (e.g., winter).
The seasonal reset between end-of-season and the target week means the recent level is
poorly predictive. Anchoring to the prior-year target-week value captures the seasonal
pattern while the base_value provides a small adjustment for year-over-year changes.

Control check: gap=203 > 120 triggers off-season reset.
  target_value = 123 (2023-11-18), base_value = 37 (2023-04-29)
  prediction = 0.85*123 + 0.15*37 = 110.1
"""

import json
import os
import pandas as pd
import numpy as np


def find_closest_within(df, target_date, max_days=21):
    """Find the row closest to target_date within max_days. Ties broken by earlier date.
    Returns the admissions value or None if no row is within range."""
    diffs = (df["date"] - target_date).abs()
    mask = diffs <= pd.Timedelta(days=max_days)
    if not mask.any():
        return None
    min_diff = diffs[mask].min()
    candidates = df[mask & (diffs == min_diff)]
    return candidates.sort_values("date").iloc[0]["admissions"]


def find_closest_overall(df, target_date):
    """Find the row closest to target_date without distance constraint. Ties broken by earlier date."""
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    candidates = df[diffs == min_diff]
    return candidates.sort_values("date").iloc[0]["admissions"]


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Handle empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])
    gap_days = (target_end_date - last_date).days

    target_value = None  # For NaN safety fallback

    if gap_days <= 120:
        # Parent logic unchanged
        analogue_date = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - analogue_date).abs()
        idx = diffs.idxmin()
        min_diff = diffs.loc[idx]

        if min_diff <= pd.Timedelta(days=21):
            seasonal_analogue_target = float(df["admissions"].iloc[idx])
        else:
            seasonal_analogue_target = None

        if gap_days <= 21:
            if seasonal_analogue_target is not None:
                forecast = 0.5 * last_obs + 0.5 * seasonal_analogue_target
            else:
                forecast = last_obs
        elif gap_days <= 60:
            n = min(3, len(df))
            recent_mean = float(df["admissions"].iloc[-n:].mean())
            if seasonal_analogue_target is not None:
                forecast = 0.5 * recent_mean + 0.5 * seasonal_analogue_target
            else:
                forecast = recent_mean
        else:
            # 61-120: parent's long branch
            n = min(3, len(df))
            recent_mean = float(df["admissions"].iloc[-n:].mean())
            if seasonal_analogue_target is not None:
                forecast = 0.7 * seasonal_analogue_target + 0.3 * recent_mean
            else:
                forecast = float(df["admissions"].iloc[idx])
    else:
        # gap_days > 120: off-season reset
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        base_analogue_date = last_date - pd.Timedelta(days=364)

        target_value = find_closest_within(df, target_analogue_date, max_days=21)
        base_value = find_closest_within(df, base_analogue_date, max_days=21)

        if target_value is not None:
            if base_value is not None:
                forecast = 0.85 * float(target_value) + 0.15 * float(base_value)
            else:
                forecast = 0.95 * float(target_value) + 0.05 * last_obs
        else:
            # Fallback: closest overall row to target_end_date - 364d
            fallback_value = find_closest_overall(df, target_analogue_date)
            if fallback_value is not None:
                forecast = float(fallback_value)
            else:
                n = min(3, len(df))
                forecast = float(df["admissions"].iloc[-n:].mean())

    # Ensure finite: if NaN, use target_value if available, else 0
    if not np.isfinite(forecast):
        if target_value is not None and np.isfinite(float(target_value)):
            forecast = float(target_value)
        else:
            forecast = 0.0

    # Clip to nonnegative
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
