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

sample_id: n068. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n033-d000", "hypothesis": "Comparing 1-week and 4-week momentum reveals whether the flu trend is accelerating or decelerating; adapting the extrapolation coefficient (0.6 accelerating, 0.3 decelerating, 0 mixed) captures momentum without over-extrapolating, expected to reduce MAE on the 28 short-lag origins compared to the parent's fixed 8-week OLS which underperforms n006's simpler 2-point trend.", "implementation_instructions": "1. Read ./input/history.csv (parse date column), sort by date. Read ./input/task.json for target_end_date. 2. Compute gap_days = (target_end_date - last_date).days. 3. If gap_days <= 28 (short-lag): If n < 5, forecast = last_obs. Otherwise: m1 = y[-1] - y[-2]; m4 = (y[-1] - y[-5]) / 4.0. If m1 and m4 have the same sign (both > 0 or both < 0) and abs(m1) > abs(m4): forecast = y[-1] + 0.6 * m1 (accelerating). Elif same sign and abs(m1) <= abs(m4): forecast = y[-1] + 0.3 * m1 (decelerating/steady). Else (opposite signs or either is zero): forecast = y[-1] (mixed, persistence). 4. If gap_days > 28 (long-lag): analogue_date = target_end_date - 364 days. Find closest history row within 14 days; if found use its value, else median of last 4 obs, else last_obs. 5. Clip forecast to max(0, forecast). If not finite, use last_obs. 6. Write {\"prediction\": forecast} to ./working/prediction.json.", "rationale": "The parent's 8-week OLS trend (MAE 683.04) underperforms n006's 2-point trend with fixed beta=0.3 (MAE 465.70), indicating the longer window overfits local noise; an adaptive rule that modulates extrapolation strength based on momentum consistency should outperform both fixed approaches by responding to regime changes in the flu season.", "title": "Multi-horizon adaptive momentum", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-19"], "expected": "m1 = 142-89 = 53, m4 = (142-70)/4 = 18; both positive and |m1|>|m4|, so accelerating branch: forecast = 142 + 0.6*53 = 173.8"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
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
