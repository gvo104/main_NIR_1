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

sample_id: n064. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n031-d000", "hypothesis": "By removing the seasonal component via year-over-year differencing before fitting a trend, the residual trend is far more stable than the raw trend. During the steep seasonal rise, the raw quadratic/linear trend overshoots because it conflates seasonal acceleration with genuine year-over-year change. The detrended approach isolates the YoY signal, producing a forecast anchored to last year's level plus a small adjustment. Expected to reduce MAE on short-lag origins during seasonal transitions (Oct-Dec and Feb-Apr).", "implementation_instructions": "1. Read task.json (target_end_date) and history.csv. Sort by date.\n2. Compute lag = (target_end_date - last_observed_date).days.\n3. If lag <= 28 (short-lag):\n   a. Select last min(6, len(df)) rows as 'recent'.\n   b. For each row in recent, compute analogue_date = row_date - 364 days. Look up that exact date in the full history.\n   c. Collect pairs where both current and analogue values exist. Need >= 4 pairs.\n   d. If >= 4 pairs: compute diff = current - analogue for each pair. Fit OLS linear (x = day offset from first pair, y = diff). Extrapolate to x_target = (target_end_date - first_pair_date).days. Get seasonal_target = value at (target_end_date - 364 days) in history (use +/-7 day fallback, then median of same month prev year). prediction = seasonal_target + extrapolated_diff.\n   e. If < 4 pairs: fall back to damped trend (last_value + 0.4 * OLS_slope_on_last_6 * gap_days, clipped at 0).\n4. If lag > 28 (long-lag): use seasonal analogue chain (exact match at target-364d, +/-7d, same-month prev year median, last-52 median).\n5. Clip at 0, ensure finite. If no rows, prediction = 0.", "rationale": "The parent (n031, MAE 7337.74) regressed from n014 (MAE 5415.93) because the quadratic extrapolation on raw values overshoots during the seasonal rise. In the short_lag case, raw values go 287→2516 over 5 weeks, but last year's same week (2023-11-11) was 2776, meaning this year is actually below last year. The raw trend sees acceleration; the detrended view sees a small negative YoY shift.", "title": "Seasonally-detrended linear trend", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-05", "2024-11-02", "2024-11-09"], "expected": "The YoY difference for 2024-11-09 vs 2023-11-11 is 2516-2776=-260. The detrended linear extrapolation adds a small adjustment to the seasonal level 4387 (2023-11-25). Prediction should be in [3000, 4800], well below the parent quadratic which would extrapolate the raw 287→2516 acceleration far above 4387."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 7337.743183673471. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Quadratic trend for short-lag origins with seasonal fallback for long-lag.

Mechanism:
- Compute lag = (target_end_date - last_observed_date).days.
- If lag <= 28 (short-lag origin):
  1. Select last min(6, len(df)) rows.
  2. If fewer than 4 rows, fall back to parent's damped trend.
  3. Compute x = day-offsets from first selected row, y = admissions.
  4. Fit quadratic: np.polyfit(x, y, 2) -> [a, b, c].
  5. Compute x_target = (target_end_date - first_selected_date).days.
  6. If a > 0 (convex/accelerating): prediction = a*x_target^2 + b*x_target + c, clip at 0.
  7. If a <= 0 (concave or linear): fall back to parent's damped trend
     (0.4 * OLS_slope * gap_days + last_value, clipped at 0).
  8. If prediction not finite, fall back to parent's damped trend.
- If lag > 28 (long-lag origin): annual analogue fallback chain
  (exact match, +/-7 days, same-month+/-1 prev year median, last-52 median).
- Fallback: if no rows at all, prediction = 0.

Rationale: During the rising phase of flu season, the recent trajectory often
shows positive acceleration (convex shape). A quadratic OLS fit captures this
curvature and produces a higher prediction than the linear damped trend. When
the quadratic coefficient is non-positive (deceleration or linear), we fall
back to the damped linear trend to avoid over-extrapolation.
"""

import json
import os
import numpy as np
import pandas as pd


def damped_trend_fallback(recent, last_observed_date, target_end_date):
    """Parent's damped linear trend: last_value + 0.4 * slope * gap_days."""
    n = len(recent)
    if n < 3:
        return float(recent.iloc[-1]["admissions"])

    first_date = recent.iloc[0]["date"]
    x = (recent["date"] - first_date).dt.days.values.astype(float)
    y = recent["admissions"].values.astype(float)

    slope, intercept = np.polyfit(x, y, 1)
    last_value = float(recent.iloc[-1]["admissions"])
    gap_days = float((target_end_date - last_observed_date).days)
    prediction = last_value + 0.4 * slope * gap_days
    return max(0.0, prediction)


def long_lag_prediction(df, target_end_date):
    """Annual analogue fallback chain for long-lag origins."""
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Fallback 1: Exact match
    exact = df[df["date"] == analogue_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # Fallback 2: Closest date within +/-7 days
    date_diffs = (df["date"] - analogue_date).abs()
    mask = date_diffs <= pd.Timedelta(days=7)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        return float(df.loc[closest_idx, "admissions"])

    # Fallback 3: Median of same month +/-1 month in previous year
    target_month = target_end_date.month
    prev_year = target_end_date.year - 1
    months_in_range = set()
    for offset in [-1, 0, 1]:
        m = (target_month + offset - 1) % 12 + 1
        months_in_range.add(m)

    mask3 = (df["date"].dt.month.isin(months_in_range)) & (
        df["date"].dt.year == prev_year
    )
    candidates3 = df[mask3]
    if len(candidates3) > 0:
        return float(candidates3["admissions"].median())

    # Fallback 4: Median of last 52 rows
    last52 = df.tail(52)
    return float(last52["admissions"].median())


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_observed_date = df.iloc[-1]["date"]
        lag = (target_end_date - last_observed_date).days

        if lag <= 28:
            # Short-lag: quadratic trend with damped fallback
            n = min(6, len(df))
            if n < 4:
                # Not enough rows for quadratic; use parent's damped trend
                prediction = damped_trend_fallback(
                    df, last_observed_date, target_end_date
                )
            else:
                recent = df.tail(n).reset_index(drop=True)
                first_date = recent.iloc[0]["date"]
                x = (recent["date"] - first_date).dt.days.values.astype(float)
                y = recent["admissions"].values.astype(float)

                # Fit quadratic: y = a*x^2 + b*x + c
                coeffs = np.polyfit(x, y, 2)
                a, b, c = coeffs[0], coeffs[1], coeffs[2]

                x_target = float((target_end_date - first_date).days)

                if a > 0:
                    # Convex/accelerating: use quadratic extrapolation
                    prediction = a * x_target**2 + b * x_target + c
                    prediction = max(0.0, prediction)
                    if not np.isfinite(prediction):
                        prediction = damped_trend_fallback(
                            recent, last_observed_date, target_end_date
                        )
                else:
                    # Concave or linear: fall back to damped trend
                    prediction = damped_trend_fallback(
                        recent, last_observed_date, target_end_date
                    )
        else:
            # Long-lag: annual analogue with fallback chain
            prediction = long_lag_prediction(df, target_end_date)

    # Ensure nonnegative and finite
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
