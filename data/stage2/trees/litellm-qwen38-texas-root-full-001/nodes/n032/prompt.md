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

sample_id: n032. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n015-d000", "hypothesis": "The parent's multi-point ratio averaging (k=1,3,5) and 4-observation smoothing dilute the strongest available signal. For the 28 origins with 14-day lag, the most recent observation is only 2 weeks before target and is highly informative. Reverting to a single ratio (value(d0)/value(d0-28)) multiplied by the single most recent observation should reduce MAE by preserving the high-signal recent value and avoiding noise from averaging ratios at different offsets.", "implementation_instructions": "1. Read task.json and history.csv as in the parent. Filter rows to date <= issue_date.\n2. Compute d0 = target_end_date - 364 days.\n3. Find val_d0 = admissions at d0 (exact or nearest within 14 days). Find val_d0_28 = admissions at d0 - 28 days (exact or nearest within 14 days).\n4. If val_d0 is not None and val_d0_28 is not None and val_d0_28 > 0: ratio = val_d0 / val_d0_28; prediction = most_recent_admissions * ratio.\n5. Fallback if ratio unavailable: if val_d0 is not None, prediction = val_d0. Otherwise prediction = mean of last 3 observations.\n6. Clamp to nonnegative finite. Write to ./working/prediction.json.", "rationale": "Ancestor n006 (single ratio, single recent observation) achieved MAE 335.90, substantially better than the parent n015's 436.28. The regression from 335.90 to 436.28 is direct evidence that multi-point averaging and smoothing introduced bias or variance that hurt overall performance.", "title": "Single-ratio with most recent observation", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25"], "expected": "The single-ratio branch is taken: prediction = 182 * (534 / val_d0_28) where val_d0_28 is the admissions value nearest 2023-10-28 within 14 days. The result is a single finite nonnegative number, not a smoothed average of 4 observations."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 436.2802632783868. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Multi-point seasonal ratio with smoothed recent level for weekly Texas influenza hospital admissions.

Mechanism:
1. Compute d0 = target_end_date - 364 days (52-week analogue date).
2. Compute multi-point seasonal ratios: for k in [1, 3, 5], compute
   ratio_k = value(d0) / value(d0 - 14*k days) using find_value_at_date with max_diff_days=14.
   Discard any ratio where the denominator is 0 or missing. Average the remaining valid ratios.
3. Compute smoothed recent: take the last 4 observations (or fewer if history is short),
   apply exponential weights [0.4, 0.3, 0.2, 0.1] (normalized to sum to 1, adjusted if fewer
   than 4 points). The most recent observation receives the highest weight.
4. Prediction = smoothed_recent * average_ratio.
5. Fallback: if average_ratio is unavailable (all denominators zero or missing), use the
   direct analogue value at d0. If analogue is also missing, use mean of last 3 observations.
6. Clamp to nonnegative finite.

Applicability: Best when the current season is tracking at a different intensity than the
previous year. Averaging multiple seasonal slope estimates at different offsets (1-week,
3-week, 5-week) reduces variance from single-week noise while preserving the core mechanism
of scaling current intensity by expected seasonal slope. The smoothed recent base further
reduces sensitivity to anomalous values in any single week.

Material deviation: None. The implementation follows the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_value_at_date(df, target_date, max_diff_days=14):
    """Find the admissions value at target_date (exact or nearest within max_diff_days)."""
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    date_diff = (df["date"] - target_date).dt.days.abs()
    mask = date_diff <= max_diff_days
    if mask.any():
        min_diff = date_diff[mask].min()
        closest = df.loc[date_diff[mask] == min_diff]
        return float(closest.iloc[0]["admissions"])

    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Defensive filter: only use rows on or before issue_date
    df = df[df["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        # Compute the 52-week analogue date (364 days = exactly 52 weeks)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))

        # Compute multi-point ratios: ratio_k = value(d0) / value(d0 - 14*k days)
        ratios = []
        for k in [1, 3, 5]:
            d_offset = pd.Timestamp(target_end_date - timedelta(days=364 + 14 * k))
            val_d0 = find_value_at_date(df, d0, max_diff_days=14)
            val_d_offset = find_value_at_date(df, d_offset, max_diff_days=14)

            if val_d0 is not None and val_d_offset is not None and val_d_offset > 0:
                ratios.append(val_d0 / val_d_offset)

        # Compute smoothed recent: last 4 observations with exponential weights
        n_recent = min(4, len(df))
        recent_values = df["admissions"].tail(n_recent).values.tolist()

        if n_recent == 4:
            weights = [0.4, 0.3, 0.2, 0.1]
        elif n_recent == 3:
            weights = [0.4, 0.3, 0.2]
        elif n_recent == 2:
            weights = [0.4, 0.3]
        else:
            weights = [0.4]

        # Normalize weights to sum to 1
        w_sum = sum(weights)
        weights = [w / w_sum for w in weights]

        # Apply weights: most recent gets highest weight (0.4)
        # recent_values is ordered oldest to newest, so reverse it
        smoothed_recent = sum(w * v for w, v in zip(weights, reversed(recent_values)))

        # Primary mechanism: smoothed recent scaled by average seasonal ratio
        if ratios:
            average_ratio = sum(ratios) / len(ratios)
            prediction = smoothed_recent * average_ratio
        else:
            # Fallback: use direct analogue
            analogue = find_value_at_date(df, d0, max_diff_days=14)
            if analogue is not None:
                prediction = analogue
            else:
                # Mean of last 3 observations
                last_n = min(3, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())

    # Ensure prediction is finite and nonnegative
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
