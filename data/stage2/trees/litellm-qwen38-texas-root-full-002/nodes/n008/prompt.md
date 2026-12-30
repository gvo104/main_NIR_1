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

sample_id: n008. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n003-d000", "hypothesis": "When the current season is in a strong upswing or downdswing, the parent's single-ratio approach assumes the current-to-prior-year ratio is constant across the season, which fails during rapid change. Blending a linear trend projection (last 6-8 weeks) with the seasonal analogue should reduce MAE on the 28 short-lag origins where the target is only 2 weeks ahead and momentum is the dominant signal.", "implementation_instructions": "1. Read history.csv and task.json as in the parent. 2. Compute the seasonal analogue exactly as the parent does (target_anchor * ratio). 3. Fit an OLS linear trend to the last min(8, n) rows using week indices as x and admissions as y. 4. Project the trend to the target date: trend_pred = intercept + slope * (target_week_index). 5. Determine lag_days = (target_end_date - last_date).days. 6. If lag_days <= 30: prediction = 0.5 * trend_pred + 0.5 * seasonal_pred. If lag_days > 30: prediction = seasonal_pred (trend unreliable over 200+ days). 7. Fallback: if slope * (target_week_index - last_week_index) would push trend_pred below 0, clip trend_pred to 0. If fewer than 4 rows available for trend, use seasonal_pred only. 8. Clip final prediction to max(0, prediction). 9. Write to ./working/prediction.json.", "rationale": "In the short_lag case, the last 6 weeks show a strong uptrend (2, 79, 46, 63, 95, 182) with a slope of ~28/week. The parent's ratio gives ~228 while a trend projection gives ~237. During rapid seasonal transitions, the ratio lags the true trajectory, and a blend captures both the seasonal level and the current momentum.", "title": "Trend-projected seasonal blend", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "prediction > 200, reflecting both the strong positive trend (slope ~28/week over last 6 weeks) and the prior-year seasonal level; the blend should exceed the pure seasonal analogue (~228) due to the upward trend component"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 360.65487021755996. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Prior-year seasonal analogue with latest-level ratio for weekly Texas influenza
hospital admissions forecasting.

Mechanism:
- Find the previous year's value at the target calendar date (target_anchor).
- Find the previous year's value at the latest available date (recent_anchor).
- Scale target_anchor by the ratio of latest admission to recent_anchor.
- This captures seasonal recurrence adjusted for current level.

Applicability:
- Works for both short-lag (recent data available) and long-lag (stale data)
  forecast origins.
- For long-lag, the ratio scales the prior-year seasonal anchor by the
  current level relative to the prior-year spring level.

No material deviations from the plan.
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
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows <= target_end_date (safety; dates should already comply)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])

        # Find target_anchor: nearest row to target_end_date - 365 within 7 days
        # If none, try -364, then -366
        target_anchor = None
        for offset in (365, 364, 366):
            target_date = target_end_date - pd.Timedelta(days=offset)
            target_anchor = find_nearest_row(df, target_date, tolerance_days=7)
            if target_anchor is not None:
                break

        # Find recent_anchor: nearest row to last_date - 365 within 7 days
        # If none, try -364, then -366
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
                    prediction = target_anchor_value * ratio
                else:
                    prediction = target_anchor_value
            else:
                # Zero denominator: fall back to target_anchor_value
                prediction = target_anchor_value
        elif target_anchor is not None:
            # recent_anchor missing: use target_anchor_value directly
            prediction = float(target_anchor["admissions"])
        else:
            # target_anchor missing: median of rows within 28 days of target_end_date - 365
            ref_date = target_end_date - pd.Timedelta(days=365)
            window = df[
                (df["date"] >= ref_date - pd.Timedelta(days=28))
                & (df["date"] <= ref_date + pd.Timedelta(days=28))
            ]
            if not window.empty:
                prediction = float(window["admissions"].median())
            else:
                prediction = float(df["admissions"].median())

        # Clip to nonnegative
        prediction = max(0.0, float(prediction))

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
