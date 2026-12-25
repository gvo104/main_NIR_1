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

sample_id: n059. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n028-d001", "hypothesis": "Blending the ratio forecast (weight 0.7) with a damped linear trend forecast (weight 0.3) captures both the prior-year seasonal shape (via ratio) and the current momentum (via trend). During the rising phase of flu season (Oct-Nov, covering most of the 28 short-lag origins), the damped trend adds a momentum component that corrects for cases where the current season's pace differs from the prior year. Expected to reduce MAE when the ratio is biased due to pace mismatch.", "implementation_instructions": "1. Read history.csv and task.json as in parent. Filter to date <= issue_date and date < target_end_date. 2. If gap_days > 28 or len(df) < 2, use seasonal_fallback (same as parent). 3. Otherwise compute ratio_forecast: find py_last (closest obs to last_date - 364d within 21d) and py_target (closest obs to target_end_date - 364d within 21d). If both found and py_last > 0: ratio_forecast = (last_val / py_last) * py_target. 4. Compute trend_forecast: take last 3 observations, compute slope = (last_val - first_val) / weeks_span, then trend_forecast = last_val + 0.5 * slope * horizon_weeks where horizon_weeks = gap_days / 7. If len(df) < 3, trend_forecast = last_val. If slope is non-finite, trend_forecast = last_val. 5. If ratio_forecast is valid (finite, nonnegative): forecast = 0.7 * ratio_forecast + 0.3 * trend_forecast. 6. If ratio_forecast is invalid (missing py values, zero denominator): forecast = trend_forecast. 7. If trend_forecast is also invalid: forecast = seasonal_fallback. 8. Clamp to [0, inf). Fallback: zero denominator in ratio triggers step 6. Missing prior-year matches trigger step 6. The damped trend itself falls back to last_val if fewer than 3 points or non-finite slope.", "rationale": "The parent's damped trend fallback (n013 mechanism) achieved MAE 5419 standalone, within 220 of the ratio's 5199. The short_lag recent rows show rapid acceleration (1070→1440→2516 in 2 weeks), giving a damped trend of 3239 vs. the ratio's ~3976. The blend (~3755) hedges between the two signals: if the prior year's peak shape is reliable, the ratio dominates; if the current season is peaking earlier or later, the trend provides a correction.", "title": "Ratio-trend convex blend", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Forecast = 0.7*(2516/2776*4387) + 0.3*(2516 + 0.5*((2516-1070)/2)*2) = 0.7*3976 + 0.3*3239 ≈ 3755, which is below the parent's ~3976 because the damped trend (3239) is lower than the ratio (3976) given the 2-week horizon and 0.5 damping."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5198.542151755334. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal ratio scaling for weekly US influenza hospital admissions.

Mechanism:
- When the last observation is within 28 days of target_end_date (short-lag branch),
  compute the ratio of the current last observation to the prior-year value at the
  same calendar position (last_date - 364d), then multiply by the prior-year value
  at the target week (target_end_date - 364d). This captures relative seasonal
  intensity and respects the expected seasonal shape, outperforming linear trend
  when the curve is non-linear (accelerating rise).
- When the last observation is more than 28 days before target_end_date (stale data),
  or when the ratio mechanism fails (missing prior-year matches, zero denominator,
  non-finite/negative result), fall back to a damped linear trend (last 3 points,
  0.5 damping) or a recency-weighted multi-year seasonal average.
- Final safety: clamp to [0, inf).

Deviation from plan: The direction specifies falling back to damped linear trend when
the ratio mechanism fails. We implement this exactly. Additionally, when gap_days > 28
or len(df) < 2, we use the parent's seasonal_fallback (recency-weighted multi-year
average) as specified in the direction's step 2.
"""

import json
import os
import numpy as np
import pandas as pd


def seasonal_fallback(df, target_end_date):
    """Recency-weighted multi-year seasonal average (up to 3 prior years)."""
    target_iso = target_end_date.isocalendar()
    tw = int(target_iso[1])  # ISO week number
    ty = int(target_iso[0])  # ISO year

    years_found = []  # list of (year, value), most recent first

    for Y in range(ty - 1, ty - 4, -1):
        # Compute the Saturday of ISO week tw in ISO year Y
        jan4 = pd.Timestamp(year=Y, month=1, day=4)
        monday_week1 = jan4 - pd.Timedelta(days=jan4.dayofweek)
        saturday_target_week = monday_week1 + pd.Timedelta(weeks=tw - 1, days=5)

        # Find closest observation in history
        date_diffs = (df["date"] - saturday_target_week).abs()
        min_diff = date_diffs.min()

        if min_diff <= pd.Timedelta(days=21):
            closest_idx = date_diffs.idxmin()
            value_Y = float(df.loc[closest_idx, "admissions"])
            years_found.append((Y, value_Y))

    # Fallback: persistence if no years found
    if not years_found:
        return float(df["admissions"].iloc[-1])

    # Compute recency weights: most recent year gets 1.0, next 0.7, next 0.49
    values = np.array([v for _, v in years_found], dtype=np.float64)
    weights = np.array([0.7**i for i in range(len(years_found))], dtype=np.float64)

    return float(np.sum(weights * values) / np.sum(weights))


def damped_trend(df, target_end_date):
    """Damped linear trend from last 3 observations with 0.5 damping factor."""
    if len(df) < 3:
        return float(df["admissions"].iloc[-1])

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])
    gap_days = (target_end_date - last_date).days

    last3 = df.tail(3)
    first_date = last3["date"].iloc[0]
    first_val = float(last3["admissions"].iloc[0])

    weeks_span = (last_date - first_date).days / 7.0
    horizon_weeks = gap_days / 7.0

    if weeks_span > 0 and np.isfinite(weeks_span) and np.isfinite(horizon_weeks):
        slope = (last_val - first_val) / weeks_span
        if np.isfinite(slope):
            forecast = last_val + 0.5 * slope * horizon_weeks
            if np.isfinite(forecast) and forecast >= 0:
                return float(forecast)

    # If trend fails, use seasonal fallback
    return seasonal_fallback(df, target_end_date)


def find_prior_year_value(df, anchor_date, max_days=21):
    """Find the observation closest to anchor_date within max_days. Returns value or None."""
    date_diffs = (df["date"] - anchor_date).abs()
    min_diff = date_diffs.min()

    if min_diff <= pd.Timedelta(days=max_days):
        closest_idx = date_diffs.idxmin()
        return float(df.loc[closest_idx, "admissions"])

    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task.get("issue_date", task["target_end_date"]))

    # Read and filter history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only observations published by issue_date and before target_end_date
    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(
        drop=True
    )

    if df.empty:
        forecast = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_date).days

        if gap_days > 28 or len(df) < 2:
            # Stale data or insufficient observations: use seasonal fallback
            forecast = seasonal_fallback(df, target_end_date)
        else:
            # Short-lag branch: seasonal ratio scaling
            # a) Find observation closest to (last_date - 364 days) within 21 days
            py_last_anchor = last_date - pd.Timedelta(days=364)
            py_last = find_prior_year_value(df, py_last_anchor, max_days=21)

            # b) Find observation closest to (target_end_date - 364 days) within 21 days
            py_target_anchor = target_end_date - pd.Timedelta(days=364)
            py_target = find_prior_year_value(df, py_target_anchor, max_days=21)

            # c) If both found and py_last > 0: compute ratio forecast
            if py_last is not None and py_target is not None and py_last > 0:
                ratio = last_val / py_last
                forecast = ratio * py_target

                # d) Validate
                if not np.isfinite(forecast) or forecast < 0:
                    forecast = damped_trend(df, target_end_date)
            else:
                # Either prior-year match missing or zero denominator: damped trend
                forecast = damped_trend(df, target_end_date)

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(forecast):
        forecast = 0.0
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
