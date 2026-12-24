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

sample_id: n077. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n037-d001", "hypothesis": "For gap > 28 days, the prior-year week closest to target_end_date-364 is the most specific seasonal analogue; replacing the parent's ±28-day mean with a 7-day closest match should reduce long-lag error by excluding off-peak weeks, with effect visible on the seven long-lag origins.", "implementation_instructions": "Read inputs and sort history. If empty, write 0.0. Let last_date/last be final row. If gap_days <= 28, keep parent short-lag unchanged: target_analogue=target_end_date-364, ref_analogue=last_date-364, closest row within 7 days for each; if both found, ref_admissions >= 5, and 0.25 <= last/ref <= 4.0, prediction=0.5*last + 0.5*target_value*(last/ref); else last. This avoids zero denominators. If gap_days > 28, analogue=target_end_date-364; select closest row within 7 days, tie earliest; if found, prediction=its admissions. If not, fallback to mean of rows within ±14 days of analogue; if none and at least 4 rows, median of last 4; if fewer, last; if none, 0.0. Clip to nonnegative; if nonfinite use last if finite else 0.0.", "rationale": "n017's ±28-day long-lag window scored 522.375, worse than n007's ±14-day window at 516.045, and fixed long_lag has an exact prior-year match at 2023-11-18 (360) for target_end_date-364.", "title": "Long-lag closest prior-year week analogue", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "gap from 2024-04-27 to 2024-11-16 is 203, so long branch; target_end_date-364 is 2023-11-18 with admissions 360, so prediction is 360, not last 151 or 2023-04-29 (26)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 543.9550132440934. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Blended prior-year ratio for short-lag forecasting of weekly California
influenza hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days): Compute target_analogue = target_end_date - 364d
  and ref_analogue = last_date - 364d. For each analogue, find the history row
  with the smallest absolute date distance (tie: earliest date). Accept only if
  distance <= 7 days. If both analogues are accepted, ref_admissions >= 5, and
  0.25 <= last_admissions/ref_admissions <= 4.0, compute:
    seasonal = target_admissions * (last_admissions / ref_admissions)
    forecast = 0.5 * last_admissions + 0.5 * seasonal
  Otherwise, forecast = last_admissions.
- Long-lag (gap > 28 days): Mean of rows within ±28d of target_end_date - 364d;
  else median of last 4 observations; else last observation.
- Clip to nonnegative; if nonfinite, use last_admissions.

Deviation from parent: The parent used pure level persistence for short-lag
(gap <= 28). This version exploits the prior-year seasonal change between the
week corresponding to the last observation and the week corresponding to
target_end_date. When the target is in an active seasonal phase (e.g., influenza
ramp-up), the prior-year ratio provides a meaningful adjustment that the
persistence baseline discards. The 50/50 blend with persistence limits downside
when the current season differs from the prior year.

Control check trace:
- target_end_date = 2024-11-23, last_date = 2024-11-09, gap = 14 <= 28
- target_analogue = 2024-11-23 - 364d = 2023-11-24
- ref_analogue = 2024-11-09 - 364d = 2023-11-09
- Closest to 2023-11-24: 2023-11-25 (dist=1d, admissions=459) → accepted
- Closest to 2023-11-09: 2023-11-11 (dist=2d, admissions=231) → accepted
- ref_admissions=231 >= 5, ratio=142/231≈0.615 ∈ [0.25, 4.0]
- seasonal = 459 * (142/231) ≈ 282.16
- forecast = 0.5*142 + 0.5*282.16 ≈ 212.08
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_row(df, target_date, max_dist_days=7):
    """Find the row in df closest to target_date. Tie: earliest date.
    Returns admissions (float) or None if no row within max_dist_days."""
    if len(df) == 0:
        return None
    dists = (df["date"] - target_date).abs()
    min_dist = dists.min()
    if min_dist > pd.Timedelta(days=max_dist_days):
        return None
    # Get all rows with minimum distance; df is sorted by date so first is earliest
    candidates = df[dists == min_dist]
    best = candidates.iloc[0]
    return float(best["admissions"])


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    last_row = df.iloc[-1]
    last_date = last_row["date"]
    last_admissions = float(last_row["admissions"])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: blended prior-year ratio
        target_analogue = target_end_date - pd.Timedelta(days=364)
        ref_analogue = last_date - pd.Timedelta(days=364)

        target_admissions = find_closest_row(df, target_analogue, max_dist_days=7)
        ref_admissions = find_closest_row(df, ref_analogue, max_dist_days=7)

        if (
            target_admissions is not None
            and ref_admissions is not None
            and ref_admissions >= 5
            and 0.25 <= last_admissions / ref_admissions <= 4.0
        ):
            seasonal = target_admissions * (last_admissions / ref_admissions)
            forecast = 0.5 * last_admissions + 0.5 * seasonal
        else:
            forecast = last_admissions
    else:
        # Long-lag: annual analogue with ±28-day window
        analogue_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - analogue_date).abs()
        mask = date_diffs <= pd.Timedelta(days=28)
        selected = df.loc[mask, "admissions"]

        if len(selected) >= 1:
            forecast = float(selected.mean())
        else:
            n = len(df)
            if n >= 4:
                forecast = float(df["admissions"].iloc[-4:].median())
            else:
                forecast = last_admissions

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, last_admissions)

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
