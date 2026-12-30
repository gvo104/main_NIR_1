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

sample_id: n058. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n028-d000", "hypothesis": "The parent's equal-weight mean ratio is biased during rapid seasonal onset because early-season ratios (when both values are low and noisy) receive the same weight as recent ratios. Exponentially weighting ratios toward recent observations and blending 50/50 with the linear trend should reduce MAE by making the forecast more responsive to the current season's level while retaining the trend momentum the parent discards. Expected effect: lower MAE on the 28 short-lag origins, especially during onset/decline phases.", "implementation_instructions": "1. Read task.json and history.csv as in parent. Compute lag_days = (target_end_date - last_obs_date).days. 2. If lag_days > 28: use parent's long-lag annual analogue logic unchanged (±7 day, ±14 day, same-month median, overall median). 3. If lag_days <= 28 and len(df) >= 2: (a) Compute up to n=min(6,len(df)) ratios as in parent: for each of the last n observations, find closest obs to (obs_date - 364d) within ±14d; if found and >0, record (recent_val/seasonal_val). (b) Apply exponential weights: w_i = 0.7^(n-1-i) where i=0 is oldest of the n. weighted_ratio = sum(w_i*r_i)/sum(w_i). (c) Compute linear trend: fit slope/intercept to last n observations (x=0..n-1, y=admissions). x_target = (target_end_date - first_window_date).days/7. trend = max(0, slope*x_target + intercept). (d) Find seasonal_at_target: closest obs to (target_end_date - 364d) within ±14d. (e) If len(pairs)>=2 and seasonal_at_target is not None: forecast = 0.5*trend + 0.5*max(0, weighted_ratio*seasonal_at_target). (f) Else: forecast = trend (if n>=2) or last observation (if n==1). 4. Clamp forecast to max(0.0, forecast). 5. Fallback: if df empty, forecast=0.0. Required inputs: history.csv, task.json. No external data needed.", "rationale": "The short_lag case shows values 2,1,5,12,27,34 over 6 weeks (strong onset). The most recent ratio (34/54≈0.63) is more representative of the current season level than the mean of all 6 ratios. The parent discards the trend entirely, which n013 showed is valuable (MAE 226.25 vs parent's 434.48).", "title": "Exponential-Weight Ratio + Trend Blend", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Branch: seasonal_at_target=102 (2023-11-25 in calendar_rows), len(pairs)>=2. Exponential weight for 2024-11-09 pair (34/54≈0.63) is 1.0 vs 0.49 for 2024-10-26 pair. Trend slope is positive (values 2→34). Forecast = 0.5*trend + 0.5*weighted_ratio*102, which exceeds the parent's pure ratio*seasonal because the 0.5*trend term adds the positive trend component (≈22.5) that the parent discards."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 434.4784657183709. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Seasonal Ratio Scaling for one-week-ahead forecasting of weekly Illinois
influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28 and len(df) >= 2 (short-lag):
  (1) For each of the last min(6, len(df)) observations, find the observation
      in history closest to (obs_date - 364 days) within ±14 days.
      Collect pairs (recent_val, seasonal_val) where seasonal_val > 0.
  (2) If at least 2 valid pairs exist and a seasonal analogue at the target
      is found: compute ratio = mean(recent_val / seasonal_val) for all valid
      pairs, then forecast = ratio * seasonal_at_target, clamped to max(0, ...).
  (3) If fewer than 2 valid pairs or no seasonal_at_target found:
      Fall back to parent's blend (0.6*trend + 0.4*seasonal, or pure trend
      if no seasonal analogue available).
- If lag_days <= 28 and len(df) == 1: use the single value.
- If lag_days > 28 (long-lag): keep parent's annual analogue logic unchanged
  (±7 day, then ±14 day, then same-month prior-year median, then overall median).
- Fallback: if empty df, forecast = 0.0.

The ratio-based approach directly encodes "this year's season is at X% of last
year's level" and scales the seasonal target accordingly, rather than averaging
a low trend with a high seasonal value. This is expected to improve MAE during
onset/decline phases where the seasonal shape is preserved but amplitude differs.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_obs(df, target_date, tolerance_days=14):
    """Find the observation in df closest to target_date within tolerance_days.
    Returns the admissions value as float, or None if no match found."""
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=tolerance_days)
    if mask.any():
        candidates = df[mask]
        closest_idx = (candidates["date"] - target_date).abs().idxmin()
        return float(df.loc[closest_idx, "admissions"])
    return None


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
            # Short-lag: try seasonal ratio scaling
            n = min(6, len(df))
            recent = df.iloc[-n:].reset_index(drop=True)

            # Collect pairs (recent_val, seasonal_val) where seasonal_val > 0
            pairs = []
            for i in range(n):
                obs_date = recent.iloc[i]["date"]
                obs_val = float(recent.iloc[i]["admissions"])
                anchor = obs_date - pd.Timedelta(days=364)
                seasonal_val = find_closest_obs(df, anchor, tolerance_days=14)
                if seasonal_val is not None and seasonal_val > 0:
                    pairs.append((obs_val, seasonal_val))

            # Find seasonal analogue at target
            target_anchor = target_end_date - pd.Timedelta(days=364)
            seasonal_at_target = find_closest_obs(df, target_anchor, tolerance_days=14)

            if len(pairs) >= 2 and seasonal_at_target is not None:
                # Compute ratio = mean(recent_val / seasonal_val)
                ratios = [r / s for r, s in pairs]
                ratio = float(np.mean(ratios))
                forecast = max(0.0, ratio * seasonal_at_target)
            else:
                # Fall back to parent's blend (0.6*trend + 0.4*seasonal)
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

                if seasonal_at_target is not None:
                    forecast = 0.6 * trend + 0.4 * seasonal_at_target
                else:
                    forecast = trend

                forecast = max(0.0, float(forecast))

        elif lag_days <= 28 and len(df) == 1:
            # Only one observation, use it
            forecast = max(0.0, float(df.iloc[-1]["admissions"]))

        else:
            # Long-lag: annual analogue logic (parent's approach)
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
