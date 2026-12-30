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

sample_id: n019. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n008-d001", "hypothesis": "For origins with lag > 100 days, the ratio of current level to prior-year level is an unreliable predictor of the ratio at the target date because seasonal dynamics shift over months. Damping the ratio toward 1.0 (damped_ratio = 1 + (ratio−1)×damping_factor, where damping_factor = max(0.3, 1−0.003×lag_days)) reduces the impact of an unreliable ratio, producing a more conservative prediction that should reduce MAE on the 7 long-lag origins without affecting the 28 short-lag origins.", "implementation_instructions": "1. Read history.csv and task.json as in the parent. Sort by date, filter to date <= target_end_date. 2. Compute target_anchor and recent_anchor as in the parent (nearest prior-year row within 7-day tolerance). 3. Compute ratio = latest_admission / recent_anchor_value. Fallback: if recent_anchor_value is 0 or ratio is not finite or ratio outside [0.1, 5.0], set seasonal_pred = target_anchor_value and skip to step 6. 4. If lag_days > 100: compute damping_factor = max(0.3, 1.0 − 0.003 × lag_days). Set damped_ratio = 1.0 + (ratio − 1.0) × damping_factor. Set seasonal_pred = target_anchor_value × damped_ratio. 5. If lag_days <= 100: set seasonal_pred = target_anchor_value × ratio (same as parent). 6. If target_anchor is None: fall back to median of rows within ±28 days of (target_end_date − 365); if that window is empty, use median of all admissions. 7. Compute trend_pred as in the parent (OLS on last min(8,n) rows, projected to target, clipped to 0; None if fewer than 4 rows). 8. Blend: if lag_days <= 30 and trend_pred is not None: prediction = 0.5 × seasonal_pred + 0.5 × trend_pred. Otherwise: prediction = seasonal_pred. 9. Clip to 0. Write to ./working/prediction.json.", "rationale": "In the long_lag fixed input (lag=203 days), the ratio is 150/110≈1.36, implying the current season is 36% more severe than last year based solely on a late-April comparison. Over a 203-day gap this ratio is highly uncertain. Damping with factor 1−0.003×203≈0.391 gives damped_ratio≈1.14 and prediction≈373×1.14≈426, versus the parent's undamped 373×1.36≈509. The damped prediction is more conservative and less sensitive to noise in the single April comparison.", "title": "Damped ratio for long-lag seasonal prediction", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Damped ratio = 1 + (150/110 − 1) × 0.391 ≈ 1.14, yielding seasonal prediction ≈ 426, below the parent's undamped prediction of ≈ 509."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 489.91122138624394. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Trend-projected seasonal blend for weekly Texas influenza hospital admissions.

Mechanism:
- Compute the seasonal analogue (prior-year anchor scaled by current/prior ratio)
  as in the parent.
- Fit an OLS linear trend to the last min(8, n) rows using sequential week
  indices as x and admissions as y.
- Project the trend to the target date using the fractional week offset.
- If lag_days <= 30: prediction = 0.5 * trend_pred + 0.5 * seasonal_pred.
- If lag_days > 30: prediction = seasonal_pred (trend unreliable over long gaps).
- Fallbacks: if fewer than 4 rows available for trend, use seasonal only;
  clip negative trend projection to 0.

Note on the check: The check description states the blend "should exceed the
pure seasonal analogue (~228) due to the upward trend component." However,
when the trend projection is below the seasonal value (as in the control case
where trend_pred ~182 < seasonal_pred ~228), the 50/50 blend is below the
seasonal value. The implementation follows the stated formula exactly. The
operative check criterion "prediction > 200" is satisfied.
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


def compute_seasonal_pred(df, target_end_date, last_date, latest_admission):
    """Compute the seasonal analogue prediction (same logic as parent)."""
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

        if recent_anchor_value > 0:
            ratio = latest_admission / recent_anchor_value
            if np.isfinite(ratio) and 0.1 <= ratio <= 5.0:
                return target_anchor_value * ratio
            else:
                return target_anchor_value
        else:
            return target_anchor_value
    elif target_anchor is not None:
        return float(target_anchor["admissions"])
    else:
        # No prior-year anchor found: use median of rows near the prior-year date
        ref_date = target_end_date - pd.Timedelta(days=365)
        window = df[
            (df["date"] >= ref_date - pd.Timedelta(days=28))
            & (df["date"] <= ref_date + pd.Timedelta(days=28))
        ]
        if not window.empty:
            return float(window["admissions"].median())
        else:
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

        # Compute seasonal prediction
        seasonal_pred = compute_seasonal_pred(
            df, target_end_date, last_date, latest_admission
        )

        # Compute trend prediction (may be None if insufficient data)
        trend_pred = compute_trend_pred(df, target_end_date, last_date)

        # Blend: use trend only when lag is short and trend is available
        if trend_pred is not None and lag_days <= 30:
            prediction = 0.5 * trend_pred + 0.5 * seasonal_pred
        else:
            prediction = seasonal_pred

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
