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

sample_id: n056. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n027-d000", "hypothesis": "The year-over-year intensity ratio estimated from recent observations (current value / same-calendar-week-last-year value) captures whether this season is running stronger or weaker than last year. Scaling the seasonal reference by this ratio produces a forecast that adapts to the relative intensity, outperforming a fixed-weight blend when the two seasons differ in pace. Expected benefit: reduced over-prediction during early onset when current values are well below last year's level at the same calendar position.", "implementation_instructions": "Read task.json and history.csv as in parent. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days > 28: use parent's annual analogue logic unchanged (closest to target-364 with ±7 then ±14, then same-month prior-year median, then overall median). If lag_days <= 28 and len(df) >= 2: (1) Compute trend_persistence exactly as parent (last 6 obs, polyfit degree 1, extrapolate to target, clamp >=0; blend 0.5*trend + 0.5*last_value). (2) Find seasonal_ref: closest obs to target_end_date - 364 within 14 days. (3) For each of the last 4 observations, find its seasonal counterpart: closest obs to (obs_date - 364 days) within 14 days. For each pair where counterpart_value > 0, compute ratio_i = obs_value / counterpart_value. (4) If at least 1 valid ratio exists: intensity = median(valid_ratios), clamp intensity to [0.2, 3.0]. seasonal_scaled = seasonal_ref * intensity (if seasonal_ref found and > 0, else seasonal_scaled = trend_persistence). forecast = 0.6 * trend_persistence + 0.4 * seasonal_scaled. (5) If no valid ratios (all denominators zero or no matches within 14 days): fall back to parent's short-lag blend (0.7 * trend_persistence + 0.3 * seasonal_ref if seasonal_ref > 0, else trend_persistence). (6) Clamp forecast to max(0, forecast). Fallback: if any step yields NaN or df is empty, output 0.0.", "rationale": "In the short_lag case, recent values (27, 34) are only ~50-63% of their year-ago counterparts (54), indicating this season is running below last year's pace. The parent's fixed 0.3 weight on the raw seasonal (102) over-anchors the forecast upward relative to the actual intensity ratio.", "title": "Ratio-based seasonal scaling", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"], "expected": "Two valid ratios computed (34/54≈0.63 and 27/54=0.5), median≈0.565, scaled seasonal≈57.6, final forecast in range [42, 52], below parent's ~58.25"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 208.7134285714286. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Seasonal-level blend for short-lag, annual analogue for long-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28 and len(df) >= 2:
  (1) Compute trend forecast: take last 6 observations, fit linear regression
      (numpy polyfit degree 1) with x = week index (0-based), y = admissions.
      Extrapolate to x = (target_end_date - first_date_in_window).days / 7.
      Clamp to max(0, result).
  (2) Compute persistence = last observed admissions value.
  (3) trend_persistence = 0.5 * trend_forecast + 0.5 * persistence.
  (4) Find seasonal reference: anchor = target_end_date - 364 days;
      among all df rows, find the one with minimum |date - anchor| within
      14 days tolerance. If found, seasonal_value = that row's admissions.
  (5) If seasonal_value is found and > 0:
        forecast = 0.7 * trend_persistence + 0.3 * seasonal_value
      If seasonal_value not found or is 0:
        forecast = trend_persistence
  (6) Clamp to max(0, forecast).
- If lag_days <= 28 and len(df) == 1: use the single value.
- If lag_days > 28: annual analogue logic (closest to target_end_date - 364
  with ±7 then ±14 tolerance, then same-month prior-year median, then overall median).
- Fallback: if any step produces NaN or the window is empty, use 0.0.

The seasonal blend anchors the short-lag forecast to the expected level for
that phase of the flu season (one year prior), reducing systematic
under-prediction during onset when current values are still low relative
to last year's peak at the same calendar time.
"""

import json
import os
import numpy as np
import pandas as pd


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

        if lag_days <= 28 and len(df) >= 2:
            # Short-lag: trend-persistence blend with seasonal reference
            n = min(6, len(df))
            window = df.iloc[-n:].reset_index(drop=True)

            y = window["admissions"].values.astype(float)
            first_date = window.iloc[0]["date"]

            # x = week index (0-based from oldest in window)
            x = np.arange(n, dtype=float)

            # Fit linear regression
            coeffs = np.polyfit(x, y, 1)
            slope, intercept = coeffs

            # Extrapolate to target_end_date
            x_target = (target_end_date - first_date).days / 7.0
            trend_forecast = slope * x_target + intercept
            trend_forecast = max(0.0, float(trend_forecast))

            # Persistence
            persistence = float(df.iloc[-1]["admissions"])

            # Trend-persistence blend
            trend_persistence = 0.5 * trend_forecast + 0.5 * persistence

            # Find seasonal reference: closest observation to target_end_date - 364
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()

            seasonal_value = None
            mask_14 = date_diffs <= pd.Timedelta(days=14)
            if mask_14.any():
                candidates = df[mask_14]
                closest_idx = (candidates["date"] - anchor).abs().idxmin()
                seasonal_value = float(df.loc[closest_idx, "admissions"])

            # Blend with seasonal reference if available and positive
            if seasonal_value is not None and seasonal_value > 0:
                forecast = 0.7 * trend_persistence + 0.3 * seasonal_value
            else:
                forecast = trend_persistence

            forecast = max(0.0, float(forecast))

        elif lag_days <= 28 and len(df) == 1:
            # Only one observation, use it
            forecast = max(0.0, float(df.iloc[-1]["admissions"]))

        else:
            # Long-lag: annual analogue logic
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()

            forecast = None

            # Try ±7 days first
            mask_7 = date_diffs <= pd.Timedelta(days=7)
            if mask_7.any():
                candidates = df[mask_7]
                closest_idx = (candidates["date"] - anchor).abs().idxmin()
                forecast = float(df.loc[closest_idx, "admissions"])
            else:
                # Try ±14 days
                mask_14 = date_diffs <= pd.Timedelta(days=14)
                if mask_14.any():
                    candidates = df[mask_14]
                    closest_idx = (candidates["date"] - anchor).abs().idxmin()
                    forecast = float(df.loc[closest_idx, "admissions"])
                else:
                    # Fallback: median of observations in the same month of the prior year
                    target_month = target_end_date.month
                    prior_year = target_end_date.year - 1

                    month_mask = (df["date"].dt.month == target_month) & (
                        df["date"].dt.year == prior_year
                    )
                    if month_mask.any():
                        forecast = float(df.loc[month_mask, "admissions"].median())
                    else:
                        # Last resort: overall median
                        forecast = (
                            float(df["admissions"].median()) if len(df) > 0 else 0.0
                        )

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
