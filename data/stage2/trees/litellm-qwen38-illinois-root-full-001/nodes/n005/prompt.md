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

sample_id: n005. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n001-d001", "hypothesis": "Fitting a linear trend to the last 4–6 weeks and extrapolating to target_end_date captures the momentum of flu season onset or decline better than flat persistence. During ramp-up (e.g., values rising from single digits to 30+), the trend forecast exceeds persistence; during decline, it falls below. This should improve MAE on the 28 short-lag origins relative to both pure persistence and the annual analogue.", "implementation_instructions": "1. Read task.json and history.csv as before. Compute lag_days. 2. If lag_days <= 28: take the last 6 observations (or all if fewer). Fit a simple linear regression (numpy polyfit degree 1) with x = week index (0-based from oldest in the window) and y = admissions. Extrapolate to x = (target_end_date - first_date_in_window).days / 7. Clamp to max(0, result). 3. If lag_days > 28: use the parent's annual analogue logic unchanged. 4. Fallback: if fewer than 2 observations available, use the single value or 0.0. If the trend extrapolation yields a negative value, clamp to 0. 5. Write to ./working/prediction.json.", "rationale": "The short_lag recent rows show a clear accelerating uptrend (2, 1, 5, 12, 27, 34 over six weeks), indicating active season onset where a flat persistence of 34 underestimates the likely next-week value. A linear fit extrapolated two weeks forward yields approximately 45, better reflecting the trajectory. The parent's annual analogue (102 from 2023-11-25) may overcorrect for early-season origins.", "title": "Linear trend extrapolation for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Lag is 14 days (≤28), so the branch selects trend extrapolation. Fitting a line to the last 6 values (2,1,5,12,27,34) gives slope ≈7.0/week; extrapolating 2 weeks from the last point (34) yields approximately 45. Forecast should be in the range [40, 50]."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 450.6. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Annual Analogue forecast for weekly Illinois influenza hospital admissions.

Mechanism: The forecast is the observed admissions value from the same calendar
position last year (target_end_date - 364 days). This exploits the strong annual
seasonality in flu admissions. In long-lag regimes (where no recent in-season
data exists), this is the primary signal. In short-lag regimes, it provides a
seasonal baseline.

Fallbacks:
- If no observation within ±7 days of anchor, expand search to ±14 days.
- If still none, use median of observations in the same calendar month of the
  prior year.
- If still none, use overall median of available history.
- Clamp to max(0, value).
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

    # Compute anchor: target_end_date - 364 days (52 weeks)
    anchor = target_end_date - pd.Timedelta(days=364)

    # Compute absolute day differences from anchor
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
                forecast = float(df["admissions"].median()) if len(df) > 0 else 0.0

    # Clamp to nonnegative
    forecast = max(0.0, forecast)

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
