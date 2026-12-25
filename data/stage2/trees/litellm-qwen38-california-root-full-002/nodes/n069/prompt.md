# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n069. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n033-d001", "hypothesis": "Using the median of all observations within ±10 days of the annual analogue date reduces forecast variance on the 7 long-lag origins compared to the parent's single-point lookup, because week-to-week variability around the flu peak (e.g., 231, 360, 459 in consecutive weeks) can bias a single point substantially.", "implementation_instructions": "1. Read ./input/history.csv (parse date), sort by date. Read ./input/task.json for target_end_date. 2. Compute gap_days = (target_end_date - last_date).days. 3. If gap_days > 28 (long-lag): analogue_date = target_end_date - Timedelta(days=364). Collect all rows where abs(row.date - analogue_date) <= 10 days. If count >= 1: forecast = median of their admissions. If no rows within 10 days: find closest row within 21 days and use its value. If no row within 21 days: if n >= 4 use median of last 4 obs, else last_obs. 4. If gap_days <= 28 (short-lag): use parent logic unchanged. K=8, fit OLS on last min(8,n) obs, project one step. Compute seasonal correction from closest row to (target_end_date - 364 days) within 21 days using same K-window OLS. forecast = trend_proj + seasonal_correction. If no analogue within 21 days, forecast = trend_proj. If n < 4, forecast = last_obs. 5. Clip to max(0, forecast). If not finite, use last_obs. 6. Write {\"prediction\": forecast} to ./working/prediction.json.", "rationale": "The calendar rows reveal high variability around the November peak: 2023-11-11=231, 2023-11-18=360, 2023-11-25=459; the parent's single closest-row approach is sensitive to which exact week is selected, while a median over the window is robust to single-week anomalies.", "title": "Median seasonal analogue window", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2024-04-20"], "expected": "Analogue date = 2024-11-16 - 364d = 2023-11-18; history rows within ±10 days include 2023-11-11(231), 2023-11-18(360), 2023-11-25(459); median = 360"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 683.0448979591838. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Local Trend with Seasonal Analogue Correction for weekly California influenza
hospital admissions forecasting.

Mechanism:
- Short-lag (gap <= 28 days):
  1. Local trend: Take the last K=8 observations (or all if n<8). Fit OLS
     y = a + b*t on t = arange(K). Project one week ahead:
     trend_proj = a + b*K.
  2. Seasonal correction: Compute analogue_date = target_end_date - 364 days.
     Find the history row closest to analogue_date (must be within 21 days).
     If found, take K observations ending at that row (or all available if
     fewer), fit the same linear trend, and compute
     trend_at_analogue = a2 + b2*K2 where K2 is the number of observations
     used. seasonal_correction = analogue_actual - trend_at_analogue.
  3. forecast = trend_proj + seasonal_correction.

- Long-lag (gap > 28 days): Use the annual analogue (target_end_date - 364
  days) as the forecast, finding the closest history row within 14 days.
  Fallbacks: median of last 4 observations, then single last observation.

Fallbacks:
- If n < 4, use last observation.
- If no analogue within 21 days, use trend_proj alone.
- Clip to nonnegative.

Rationale: The parent's global OLS over all ~111 rows represents a very slow
drift that cannot capture sharp recent acceleration. The local 8-week trend
captures current momentum, while the seasonal analogue correction captures
the expected level at the target's position in the flu cycle. When the season
is in transition (rapidly rising or falling), this decomposition outperforms
a single global model.

Deviation: None significant. Implementation follows the direction instructions
exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def fit_linear_trend(y, t):
    """Fit OLS y = a + b*t. Returns (a, b)."""
    X = np.column_stack([np.ones(len(y)), t])
    coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return coeffs[0], coeffs[1]


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Get last observation
    last_row = df.iloc[-1]
    last_date = last_row["date"]
    last_admissions = float(last_row["admissions"])

    gap_days = (target_end_date - last_date).days
    n = len(df)

    if gap_days <= 28:
        # Short-lag: Local trend + seasonal analogue correction
        if n < 4:
            forecast = last_admissions
        else:
            K = 8
            # Step 1: Local trend from last K observations
            K_use = min(K, n)
            recent_y = df["admissions"].iloc[-K_use:].values.astype(float)
            t = np.arange(K_use, dtype=float)
            a, b = fit_linear_trend(recent_y, t)
            trend_proj = a + b * K_use  # Project one step beyond last obs

            # Step 2: Seasonal correction
            analogue_date = target_end_date - pd.Timedelta(days=364)

            # Find closest row to analogue_date
            date_diffs = (df["date"] - analogue_date).abs()
            min_diff_idx = date_diffs.idxmin()
            min_diff = date_diffs.loc[min_diff_idx]

            if min_diff <= pd.Timedelta(days=21):
                # Found analogue within 21 days
                analogue_actual = float(df.loc[min_diff_idx, "admissions"])

                # Take K observations ending at the analogue row
                idx = int(min_diff_idx)
                K2 = min(K, idx + 1)  # Can't use more than available up to that row
                analogue_y = (
                    df["admissions"].iloc[idx - K2 + 1 : idx + 1].values.astype(float)
                )
                t2 = np.arange(K2, dtype=float)
                a2, b2 = fit_linear_trend(analogue_y, t2)
                trend_at_analogue = a2 + b2 * K2

                seasonal_correction = analogue_actual - trend_at_analogue
                forecast = trend_proj + seasonal_correction
            else:
                # No analogue within 21 days, use trend_proj alone
                forecast = trend_proj
    else:
        # Long-lag: annual analogue (parent logic unchanged)
        analogue_date = target_end_date - pd.Timedelta(days=364)

        date_diffs = (df["date"] - analogue_date).abs()
        min_diff_idx = date_diffs.idxmin()
        min_diff = date_diffs.loc[min_diff_idx]

        if min_diff <= pd.Timedelta(days=14):
            forecast = float(df.loc[min_diff_idx, "admissions"])
        else:
            if n >= 4:
                forecast = float(df["admissions"].iloc[-4:].median())
            else:
                forecast = last_admissions

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, last_admissions)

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
