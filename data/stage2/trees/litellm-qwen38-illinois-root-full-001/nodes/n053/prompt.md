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

sample_id: n053. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n025-d001", "hypothesis": "Fitting an exponential y=a·b^t to the last 4–6 weeks when the series is monotonically rising captures the multiplicative growth dynamics of flu onset, which are faster than what a linear damped trend can represent. This uses the actual recent dynamics rather than last year's shape, making it robust when this year's season differs from last year's. Expected to outperform persistence during strong onset phases.", "implementation_instructions": "Read history.csv and task.json. Compute lag_days = (target_end_date - last_observed_date).days. If lag_days > 28: use annual analogue (same as parent). If lag_days <= 28: (1) Take the last up-to-6 values. (2) Check if the last 3 values are strictly increasing (v[-1]>v[-2]>v[-3]). If not, forecast = last_value. (3) If yes, fit an exponential model: take log of values (add 1 to avoid log(0)), fit a linear regression of log(y+1) vs time index (0,1,2,...) using the last min(6, len) points. (4) Extrapolate by weeks_ahead = lag_days / 7. (5) forecast = exp(predicted_log_value) - 1. (6) Cap forecast at 3 × last_value to prevent runaway. (7) If the fitted growth rate b <= 1.0, fall back to persistence. Fallback: if fewer than 3 positive values available, use persistence. Clamp to max(0, forecast).", "rationale": "The short_lag fixed input shows values 5,12,27,34 over the last 4 weeks with growth ratios 2.4, 2.25, 1.26—clearly multiplicative growth that a linear trend (parent's damped delta) underestimates. The parent adds only ~5.5 to persistence, while an exponential fit would project 34×1.5²≈77, better matching the observed acceleration pattern in flu onset.", "title": "Exponential growth extrapolation for rising short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-19", "2024-11-02", "2024-11-09"], "expected": "Last 3 values (5, 27, 34) are strictly increasing, triggering the exponential branch. The fitted growth rate b > 1 (growth ratios ~2.25, 1.26 give b≈1.6), and 2-week extrapolation yields forecast ≈ 34×1.6² ≈ 87, capped at 3×34=102, so forecast is in range [50, 102], well above persistence (34)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 271.85714285714283. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Damped last-two-delta trend for short-lag forecasting of weekly Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days > 28 (long-lag branch): use annual analogue logic from parent.
- If lag_days <= 28 (short-lag branch):
  - Let v be admissions sorted by date.
  - If fewer than 3 rows, forecast = last value.
  - persistence = last value.
  - If persistence >= 10, v[-1]-v[-2] > 0, and v[-2]-v[-3] > 0:
      d1 = v[-1] - v[-2]
      d2 = v[-2] - v[-3]
      step = 0.5 * min((d1+d2)/2, persistence)
      forecast = persistence + step
  - Else: forecast = persistence.
- Clamp to max(0, forecast). If history is empty, forecast = 0.0.

This captures onset acceleration in rising short-lag origins (e.g., early-season
surge) while the conditional fallback to persistence limits harm in flat or
declining weeks. The damping factor (0.5) and cap (persistence) prevent
over-extrapolation of short-term trends.
"""

import json
import os
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: empty history
    if len(df) == 0:
        forecast = 0.0
    else:
        last_observed_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_observed_date).days

        if lag_days <= 28:
            # Short-lag branch: damped last-two-delta trend
            v = df["admissions"].values

            if len(v) < 3:
                forecast = last_value
            else:
                persistence = float(v[-1])
                d1 = float(v[-1] - v[-2])
                d2 = float(v[-2] - v[-3])

                if persistence >= 10 and d1 > 0 and d2 > 0:
                    step = 0.5 * min((d1 + d2) / 2.0, persistence)
                    forecast = persistence + step
                else:
                    forecast = persistence
        else:
            # Long-lag branch: annual analogue logic (same as parent)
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
                        forecast = float(df["admissions"].median())

    # Clamp to nonnegative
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
