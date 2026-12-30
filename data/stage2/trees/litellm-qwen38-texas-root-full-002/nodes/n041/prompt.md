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

sample_id: n041. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n019-d001", "hypothesis": "The single-nearest-row anchor is sensitive to date misalignment when the prior-year season changes rapidly near the target date. A distance-weighted average of all prior-year rows within ±21 days of the anchor date produces a more robust seasonal level, reducing variance in the prediction. The short_lag calendar rows (2023-11-11=427, 2023-11-25=534) show a 25% change over 2 weeks, confirming that anchor selection matters.", "implementation_instructions": "1. Load history.csv, sort by date, filter to dates <= target_end_date. 2. Compute target_ref_date = target_end_date - 365 days. 3. Find all rows in history within ±21 days of target_ref_date. If none, expand to ±35. If still none, use median of all admissions as anchor. 4. Compute target_anchor = weighted average of admissions for those rows, with weight = 1.0 / (1.0 + abs(date_diff_days)) for each row. 5. Compute recent_ref_date = last_date - 365 days. Find all rows within ±21 days of recent_ref_date. If none, expand to ±35. Compute recent_anchor as distance-weighted average similarly. 6. If recent_anchor > 0 and finite: ratio = latest_admission / recent_anchor. 7. If ratio is finite and in [0.1, 5.0]: prediction = target_anchor * ratio. 8. If ratio out of bounds or recent_anchor is zero: prediction = target_anchor. 9. No damping, no trend blend. Clip to max(0, prediction). Fallback: if no prior-year rows found at any tolerance, prediction = median of all admissions.", "rationale": "The calendar_rows for short_lag show 2023-11-11 (427) and 2023-11-25 (534), a 107-unit difference over 14 days. The target date 2023-11-23 falls between them. The parent selects only 2023-11-25 (2 days away), ignoring that the true value at 2023-11-23 might be closer to the interpolation. A distance-weighted average of both rows (and any others in the window) would give a more accurate anchor.", "title": "Distance-weighted multi-analogue seasonal anchor", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "Target anchor is a distance-weighted average including 2023-11-25 (534, weight ~1/3) and 2023-11-11 (427, weight ~1/13), yielding an anchor between 427 and 534 but closer to 534 (approximately 510-520). Prediction = this weighted anchor * (182 / recent_anchor_weighted). No damping or trend blend applied."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 479.3184941135167. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Damped ratio for long-lag seasonal prediction of weekly Texas influenza hospital admissions.

Mechanism:
- Compute the seasonal analogue (prior-year anchor scaled by current/prior ratio) as in the parent.
- When lag_days > 100, the ratio of current level to prior-year level is unreliable because
  seasonal dynamics shift over months. Damp the ratio toward 1.0 using:
    damping_factor = max(0.3, 1.0 - 0.003 * lag_days)
    damped_ratio = 1.0 + (ratio - 1.0) * damping_factor
  This produces a more conservative prediction less sensitive to noise in a single comparison.
- When lag_days <= 100, use the undamped ratio (same as parent).
- Fit an OLS linear trend to the last min(8, n) rows and project to target date.
- If lag_days <= 30 and trend is available: blend 50/50 with seasonal prediction.
- If lag_days > 30: use seasonal prediction only.
- Fallbacks: if target_anchor is None, use median of rows near prior-year date; if that
  window is empty, use median of all admissions. Clip final prediction to 0.

Check trace (long_lag case):
  last_date=2024-04-27, latest=150, target_end=2024-11-16, lag=203 days
  target_anchor: nearest to 2023-11-16 -> 2023-11-18 (373)
  recent_anchor: nearest to 2023-04-27 -> 2023-04-29 (110)
  ratio = 150/110 ≈ 1.3636
  damping_factor = max(0.3, 1.0 - 0.003*203) = max(0.3, 0.391) = 0.391
  damped_ratio = 1.0 + 0.3636*0.391 ≈ 1.1422
  seasonal_pred = 373 * 1.1422 ≈ 426.0
  Since lag > 30, prediction = seasonal_pred ≈ 426.0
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


def compute_seasonal_pred(df, target_end_date, last_date, latest_admission, lag_days):
    """
    Compute the seasonal analogue prediction with damped ratio for long lags.
    """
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
                if lag_days > 100:
                    # Damp the ratio toward 1.0 for long lags
                    damping_factor = max(0.3, 1.0 - 0.003 * lag_days)
                    damped_ratio = 1.0 + (ratio - 1.0) * damping_factor
                    return target_anchor_value * damped_ratio
                else:
                    return target_anchor_value * ratio
            else:
                # Ratio out of bounds: use target_anchor directly
                return target_anchor_value
        else:
            # Zero denominator: use target_anchor directly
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

        # Compute seasonal prediction (with damped ratio for long lags)
        seasonal_pred = compute_seasonal_pred(
            df, target_end_date, last_date, latest_admission, lag_days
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
