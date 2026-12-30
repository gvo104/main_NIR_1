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

sample_id: n039. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n018-d001", "hypothesis": "The current season's intensity can be estimated more robustly from several recent contemporaneous current/prior-year pairs than from the last week alone; applying the median scale to the prior-year target should reduce single-week noise and use information the parent discards.", "implementation_instructions": "Read task.json and history.csv; keep date <= issue_date; if empty write 0. Let latest be the last admission. Find target_anchor as the nearest row within 7 days to target_end_date minus 365, trying 364/366 if needed. For each of the last up to 4 rows, find the prior-year row nearest date minus 365 (try 364/366) within 7 days. For each pair with prior value > 0, compute current/prior; let scale be the median of valid ratios, or 1 if none. If target_anchor exists and target_anchor_value > 0: prediction = target_anchor_value * scale; if prediction == 0 and latest > 0, set prediction = latest. If target_anchor is missing or nonpositive: prediction = latest if latest > 0 else 0. If scale is nonfinite, set scale = 1 before use. Clip to 0. Zero prior-year denominators are excluded. Deterministic O(n).", "rationale": "The fixed long_lag case supplies six current spring rows, including 2024-04-27=150, plus prior-year anchors 2023-04-29=110 and 2023-11-18=373, so multiple aligned current/prior-year scales are available for a 203-day forecast.", "title": "Multi-point current-to-prior-year scale transfer", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"], "expected": "scale-transfer branch active: the pair 2024-04-27=150 and 2023-04-29=110 is included in the median scale, target_anchor 2023-11-18=373 is used, and the output is finite nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 490.2469387755103. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Additive seasonal naive (seasonal differencing) for weekly Texas influenza hospital admissions.

Mechanism:
- Compute target_anchor: nearest observation to (target_end_date - 365 days) within 7-day tolerance.
- Compute recent_anchor: nearest observation to (last_date - 365 days) within 7-day tolerance.
- Additive seasonal prediction: latest_admission + (target_anchor_value - recent_anchor_value).
  This captures the prior-year week-over-week change as an additive adjustment, which better
  reflects seasonal acceleration when the prior-year change is large relative to current level.
- Fit OLS linear trend to the last min(8, n) rows, projected to target date.
- If lag_days <= 30 and trend is available: prediction = 0.5 * additive_seasonal + 0.5 * trend_pred.
- Otherwise: prediction = additive_seasonal.
- Fallbacks: if recent_anchor is None, use target_anchor_value. If target_anchor is None,
  use latest_admission. If both None, use median of all admissions.
- Clip final prediction to 0.

Control check trace:
  target_end_date=2024-11-23, last_date=2024-11-09, latest=182, lag_days=14
  target_anchor: 2024-11-23 - 365d = 2023-11-24 -> nearest is 2023-11-25 (534)
  recent_anchor: 2024-11-09 - 365d = 2023-11-09 -> nearest is 2023-11-11 (427)
  additive_seasonal = 182 + (534 - 427) = 289  (matches expected check)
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


def compute_additive_seasonal(df, target_end_date, last_date, latest_admission):
    """Compute additive seasonal prediction using seasonal differencing."""
    # Find target_anchor: nearest row to target_end_date - 365 (or 364/366)
    target_anchor = None
    for offset in (365, 364, 366):
        target_date = target_end_date - pd.Timedelta(days=offset)
        target_anchor = find_nearest_row(df, target_date, tolerance_days=7)
        if target_anchor is not None:
            break

    # Find recent_anchor: nearest row to last_date - 365 (or 364/366)
    recent_anchor = None
    for offset in (365, 364, 366):
        recent_date = last_date - pd.Timedelta(days=offset)
        recent_anchor = find_nearest_row(df, recent_date, tolerance_days=7)
        if recent_anchor is not None:
            break

    if target_anchor is not None and recent_anchor is not None:
        target_anchor_value = float(target_anchor["admissions"])
        recent_anchor_value = float(recent_anchor["admissions"])
        additive_seasonal = latest_admission + (
            target_anchor_value - recent_anchor_value
        )
        return additive_seasonal
    elif target_anchor is not None:
        # Fallback: if recent_anchor is None, use target_anchor_value
        return float(target_anchor["admissions"])
    elif recent_anchor is not None:
        # If target_anchor is None, use latest_admission per instructions
        return latest_admission
    else:
        # Both None: use median of all admissions
        return float(df["admissions"].median())


def compute_trend_pred(df, target_end_date, last_date):
    """
    Fit OLS linear trend to the last min(8, n) rows and project to target date.
    Returns None if fewer than 4 rows are available.
    """
    n = len(df)
    trend_n = min(8, n)

    if trend_n < 4:
        return None

    trend_df = df.iloc[-trend_n:].reset_index(drop=True)
    x = np.arange(trend_n, dtype=float)
    y = trend_df["admissions"].values.astype(float)

    # OLS linear fit: y = slope * x + intercept
    slope, intercept = np.polyfit(x, y, 1)

    # Target week index: the last row is at index trend_n - 1,
    # the target is lag_days/7 weeks beyond that.
    lag_days = (target_end_date - last_date).days
    target_week_index = (trend_n - 1) + lag_days / 7.0

    trend_pred = intercept + slope * target_week_index

    # Clip negative projections to 0
    if trend_pred < 0:
        trend_pred = 0.0

    return trend_pred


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
        latest_admission = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_date).days

        # Compute additive seasonal prediction
        additive_seasonal = compute_additive_seasonal(
            df, target_end_date, last_date, latest_admission
        )

        # Clip to 0 if negative
        additive_seasonal = max(0.0, additive_seasonal)

        # Compute trend prediction (may be None if insufficient data)
        trend_pred = compute_trend_pred(df, target_end_date, last_date)

        # Blend: use trend only when lag is short and trend is available
        if trend_pred is not None and lag_days <= 30:
            prediction = 0.5 * additive_seasonal + 0.5 * trend_pred
        else:
            prediction = additive_seasonal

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
