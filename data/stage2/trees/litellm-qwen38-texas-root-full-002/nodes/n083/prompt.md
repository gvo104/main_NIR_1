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

sample_id: n083. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n040-d001", "hypothesis": "For short-lag origins (≤28 days), the seasonal ratio captures the level but not the immediate week-over-week momentum. Adding 0.5× the last weekly change as a small adjustment improves forecasts during rapid seasonal upswings or downdswings, while remaining conservative enough to avoid the overfitting that caused n008's OLS trend blend to degrade MAE to 489.91.", "implementation_instructions": "1-7. Identical to single-week ratio: load history, find target_anchor (nearest to target_end_date−365 within ±14, expand ±28, fallback median), compute single-week ratio from last row vs its prior-year counterpart (±7 days), base_prediction = anchor×ratio if ratio valid else anchor. 8. Momentum adjustment: compute lag_days = (target_end_date − last_date).days. If lag_days ≤ 28 AND len(df) ≥ 2: momentum = last_adm − second_last_adm; prediction = base_prediction + 0.5 × momentum. If lag_days > 28 OR len(df) < 2: prediction = base_prediction (no adjustment). 9. prediction = max(0.0, prediction). Write to ./working/prediction.json. Fallback: if fewer than 2 rows, skip momentum. If no counterpart or zero denominator, base_prediction = anchor (ratio=None).", "rationale": "n008's 50/50 OLS trend blend degraded MAE to 489.91 vs n003's 360.65, showing that aggressive trend blending is harmful. However, a minimal 2-point momentum term (0.5× one weekly difference) is a much smaller perturbation that may capture near-term direction without the variance introduced by fitting a line to multiple points.", "title": "Single-week ratio with momentum adjustment", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "lag_days=203 > 28, so momentum adjustment is skipped; prediction = 373 × (150/110) ≈ 508.7 using single-week ratio with no trend adjustment"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 442.7482612850875. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Smoothed-ratio seasonal prediction without trend blend or damping for weekly Texas influenza hospital admissions.

Mechanism:
- Load history, sort by date, filter to dates <= target_end_date.
- Find target_anchor: nearest row to (target_end_date - 365) within ±14 days; expand to ±28 if needed; fallback to median of all admissions.
- Compute smoothed ratio: take the last min(3, n) rows. For each, find its prior-year counterpart (date - 365, within ±7 days).
  If >= 2 counterparts found: ratio = mean(current values) / mean(counterpart values).
  If exactly 1 counterpart: ratio = that row's value / its counterpart value.
  If 0 counterparts: ratio = None.
- If ratio is valid (finite, in [0.1, 5.0]): prediction = target_anchor_value * ratio.
- Otherwise: prediction = target_anchor_value.
- No damping, no trend blend, regardless of lag_days.
- Clip to max(0, prediction).

Deviation from parent (n019):
- Removed OLS trend blend (50/50 for short lag) which degraded MAE (n003 MAE 360.65 vs n019 MAE 479.32).
- Removed ratio damping for long lag which biased predictions toward prior-year level.
- Replaced single-week ratio with 3-week smoothed ratio to reduce noise while preserving signal.

Check trace (short_lag case):
  last_date=2024-11-09, target_end=2024-11-23, lag=14 days
  target_anchor: nearest to 2023-11-23 -> 2023-11-25 (534)
  Last 3 rows: (2024-11-09, 182), (2024-11-02, 95), (2024-10-26, 63)
  Prior-year counterparts found for all 3 (within ±7 days of date-365)
  ratio = mean(182, 95, 63) / mean(c1, c2, c3)
  prediction = 534 * ratio (finite nonnegative)
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_row(df, target_date, tolerance_days=7):
    """Find the row in df whose date is nearest to target_date within tolerance_days."""
    if df.empty:
        return None
    diffs = (df["date"] - target_date).abs()
    idx = diffs.idxmin()
    if diffs[idx] <= pd.Timedelta(days=tolerance_days):
        return df.loc[idx]
    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_date).days

        # Step 1: Find target_anchor
        target_anchor_value = None
        for tolerance in (14, 28):
            target_date = target_end_date - pd.Timedelta(days=365)
            row = find_nearest_row(df, target_date, tolerance_days=tolerance)
            if row is not None:
                target_anchor_value = float(row["admissions"])
                break

        if target_anchor_value is None:
            # Fallback: median of all admissions
            target_anchor_value = float(df["admissions"].median())

        # Step 2: Compute smoothed ratio from last min(3, n) rows
        n = len(df)
        window_size = min(3, n)
        recent = df.iloc[-window_size:].reset_index(drop=True)

        current_values = []
        counterpart_values = []

        for i in range(len(recent)):
            row_date = recent["date"].iloc[i]
            row_adm = float(recent["admissions"].iloc[i])
            prior_year_date = row_date - pd.Timedelta(days=365)
            counterpart = find_nearest_row(df, prior_year_date, tolerance_days=7)
            if counterpart is not None:
                current_values.append(row_adm)
                counterpart_values.append(float(counterpart["admissions"]))

        n_counterparts = len(counterpart_values)

        if n_counterparts >= 2:
            mean_current = float(np.mean(current_values))
            mean_counterpart = float(np.mean(counterpart_values))
            if mean_counterpart > 0:
                ratio = mean_current / mean_counterpart
            else:
                ratio = None
        elif n_counterparts == 1:
            if counterpart_values[0] > 0:
                ratio = current_values[0] / counterpart_values[0]
            else:
                ratio = None
        else:
            ratio = None

        # Step 3: Apply ratio or fallback to anchor
        if ratio is not None and np.isfinite(ratio) and 0.1 <= ratio <= 5.0:
            prediction = target_anchor_value * ratio
        else:
            prediction = target_anchor_value

        prediction = max(0.0, float(prediction))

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
