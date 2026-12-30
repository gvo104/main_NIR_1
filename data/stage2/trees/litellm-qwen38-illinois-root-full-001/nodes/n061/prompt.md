# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n061. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n029-d001", "hypothesis": "The ratio of this season's current level to last year's level at the same calendar position captures the relative intensity of the season. Multiplying this ratio by last year's value at the target date provides a forecast that naturally scales with seasonal strength, adapting to both mild and severe seasons without the fixed-weight assumption of additive blending.", "implementation_instructions": "For short-lag (lag_days <= 28): (1) Find seasonal_target: observation in df closest to (target_end_date - 364 days) within ±14 days. (2) Find seasonal_current: observation in df closest to (last_obs_date - 364 days) within ±14 days. (3) If both found and seasonal_current > 0: ratio = last_obs_value / seasonal_current, clamped to [0.3, 3.0]. Forecast = ratio * seasonal_target. (4) If either not found or seasonal_current == 0: fall back to linear trend + seasonal blend (fit linear trend on last min(6,n) obs, find seasonal_target, forecast = 0.6*max(0,trend) + 0.4*seasonal_target; if no seasonal_target, use trend alone). For long-lag (lag_days > 28): use annual analogue (closest obs to target_end_date - 364 days within ±7, else ±14, else same-month prior year median, else overall median). Fallbacks: len(df)==0 → 0; len(df)==1 → that value. Clamp to max(0, value). Required inputs: ./input/history.csv, ./input/task.json.", "rationale": "The parent's additive blend (0.6*trend + 0.4*seasonal) assumes a fixed linear relationship between trend and seasonal level regardless of season intensity. When this season is much weaker than last year (e.g., current=34 vs last year=54 at same time, ratio≈0.63), the additive blend over-weights the seasonal anchor and under-weights the current trajectory. A multiplicative ratio adapts to the actual season strength.", "title": "Seasonal Ratio Scaling", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "seasonal_current = 54 (2023-11-11, closest to 2024-11-09 minus 364 = 2023-11-09, 2 days away). seasonal_target = 102 (2023-11-25, closest to 2024-11-23 minus 364 = 2023-11-23, 2 days away). ratio = 34/54 ≈ 0.63. Forecast ≈ 0.63 * 102 ≈ 64.2."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 305.93167315381913. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Exponential Growth Trend for Short-Lag: one-week-ahead forecasting of weekly
Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days > 28: use long-lag annual analogue logic (unchanged from parent).
- If lag_days <= 28 and len(df) >= 4:
  a. Take the last min(6, len(df)) observations.
  b. If at least 4 of these values are >= 5 and all are > 0:
     Fit log-linear model y = exp(a + b*x) via numpy polyfit on (x, log(y)).
     If b > 0 (accelerating):
       - Compute trend_exp = exp(a + b * x_target)
       - Find seasonal analogue: observation closest to (target_end_date - 364 days) within ±14 days.
       - If seasonal found: forecast = 0.6 * trend_exp + 0.4 * seasonal
       - Else: forecast = trend_exp
     If b <= 0 or result non-finite: fall back to parent's linear trend + seasonal blend.
  c. If fewer than 4 values >= 5 or any value is 0 or polyfit fails:
     fall back to parent's linear trend + seasonal blend.
- If lag_days <= 28 and len(df) in [2, 3]: use parent's linear trend + seasonal blend.
- If lag_days <= 28 and len(df) == 1: use the single value.
- Fallback for empty df: forecast = 0.0.
- All forecasts clamped to max(0, value).

Deviation from plan: The plan specifies fitting on all n values in the window.
If any value is 0, log(0) is undefined, so we fall back to the linear trend.
This is a necessary guard against undefined behavior. Additionally, we check
that the exponential result is finite before using it.
"""

import json
import os
import numpy as np
import pandas as pd


def _linear_trend_blend(df, target_end_date):
    """Parent's linear trend + seasonal blend for short-lag cases."""
    n = min(6, len(df))
    window = df.iloc[-n:].reset_index(drop=True)
    y = window["admissions"].values.astype(float)
    first_date = window.iloc[0]["date"]
    x = np.arange(n, dtype=float)

    try:
        coeffs = np.polyfit(x, y, 1)
        slope, intercept = coeffs
        x_target = (target_end_date - first_date).days / 7.0
        trend = slope * x_target + intercept
        trend = max(0.0, float(trend))
    except Exception:
        trend = max(0.0, float(df.iloc[-1]["admissions"]))

    # Find seasonal analogue
    anchor = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - anchor).abs()
    mask = date_diffs <= pd.Timedelta(days=14)

    if mask.any():
        candidates = df[mask]
        closest_idx = (candidates["date"] - anchor).abs().idxmin()
        seasonal = float(df.loc[closest_idx, "admissions"])
        forecast = 0.6 * trend + 0.4 * seasonal
    else:
        forecast = trend

    return max(0.0, float(forecast))


def _long_lag_forecast(df, target_end_date):
    """Long-lag: annual analogue logic (parent's approach)."""
    anchor = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - anchor).abs()

    # Try ±7 days first
    mask_7 = date_diffs <= pd.Timedelta(days=7)
    if mask_7.any():
        candidates = df[mask_7]
        closest_idx = (candidates["date"] - anchor).abs().idxmin()
        return float(df.loc[closest_idx, "admissions"])
    else:
        # Try ±14 days
        mask_14 = date_diffs <= pd.Timedelta(days=14)
        if mask_14.any():
            candidates = df[mask_14]
            closest_idx = (candidates["date"] - anchor).abs().idxmin()
            return float(df.loc[closest_idx, "admissions"])
        else:
            # Fallback: median of observations in the same month of the prior year
            target_month = target_end_date.month
            prior_year = target_end_date.year - 1

            month_mask = (df["date"].dt.month == target_month) & (
                df["date"].dt.year == prior_year
            )
            if month_mask.any():
                return float(df.loc[month_mask, "admissions"].median())
            else:
                # Last resort: overall median
                return float(df["admissions"].median()) if len(df) > 0 else 0.0


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        forecast = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28 and len(df) >= 4:
            # Try exponential growth trend
            n = min(6, len(df))
            window = df.iloc[-n:].reset_index(drop=True)
            y = window["admissions"].values.astype(float)
            first_date = window.iloc[0]["date"]
            x = np.arange(n, dtype=float)

            used_exp = False
            if np.sum(y >= 5) >= 4 and np.all(y > 0):
                try:
                    log_y = np.log(y)
                    coeffs = np.polyfit(x, log_y, 1)
                    b, a = coeffs  # polyfit returns [slope, intercept]
                    if b > 0:
                        x_target = (target_end_date - first_date).days / 7.0
                        trend_exp = float(np.exp(a + b * x_target))
                        if np.isfinite(trend_exp) and trend_exp >= 0:
                            # Find seasonal analogue
                            anchor = target_end_date - pd.Timedelta(days=364)
                            date_diffs = (df["date"] - anchor).abs()
                            mask = date_diffs <= pd.Timedelta(days=14)

                            if mask.any():
                                candidates = df[mask]
                                closest_idx = (
                                    (candidates["date"] - anchor).abs().idxmin()
                                )
                                seasonal = float(df.loc[closest_idx, "admissions"])
                                forecast = 0.6 * trend_exp + 0.4 * seasonal
                            else:
                                forecast = trend_exp

                            forecast = max(0.0, float(forecast))
                            used_exp = True
                except Exception:
                    pass

            if not used_exp:
                # Fall back to parent's linear trend + seasonal blend
                forecast = _linear_trend_blend(df, target_end_date)

        elif lag_days <= 28 and len(df) >= 2:
            # Short-lag with 2-3 observations: use parent's linear trend + seasonal blend
            forecast = _linear_trend_blend(df, target_end_date)

        elif lag_days <= 28 and len(df) == 1:
            # Only one observation
            forecast = max(0.0, float(df.iloc[-1]["admissions"]))

        else:
            # Long-lag: annual analogue logic
            forecast = _long_lag_forecast(df, target_end_date)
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
