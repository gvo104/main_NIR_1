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

sample_id: n068. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n033-d000", "hypothesis": "In the short-lag regime, a strong directional trend (e.g., rapid seasonal rise) makes the last observation a poor proxy for the target-week value. Replacing the last-observation component with a linear trend extrapolation to the target date captures momentum and should reduce MAE on the 28 short-lag origins where the seasonal trajectory is steep.", "implementation_instructions": "For short-lag (gap_days ≤ 28): (1) Take the last min(6, n) rows and fit OLS linear regression of admissions on week-index (0-based from oldest). (2) Compute gap_weeks = gap_days / 7. (3) trend_forecast = last_obs + slope × gap_weeks. (4) Compute seasonal_analogue as in parent (mean of rows within 14 days of target_end_date − 364). (5) If has_analogue: prediction = 0.5 × max(trend_forecast, 0) + 0.5 × seasonal_analogue. Else: prediction = max(trend_forecast, 0). (6) Clip to [0, ∞). For long-lag (gap > 28): keep parent logic unchanged (seasonal_analogue or 0.0). Fallback: if n < 2, use last_obs directly. If slope is non-finite, fall back to last_obs for the trend component.", "rationale": "The short_lag fixed input shows a clear accelerating rise (287→261→548→1070→1440→2516 over 6 weeks). The parent's 0.5×2516+0.5×4387=3451.5 ignores the positive slope of ~434/week, underestimating the target-week value relative to what the trend implies.", "title": "Trend-Weighted Short-Lag Forecast", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "prediction > 3451 (parent value 0.5×2516+0.5×4387) because the positive OLS slope (~434/wk) extrapolated 2 weeks ahead yields trend_forecast ≈ 3385, so the blend 0.5×3385+0.5×4387 ≈ 3886 > 3451"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5518.097142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Multi-Week Seasonal Analogue Averaging for weekly US influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_obs_date).days
- Compute target_last_year = target_end_date - 364 days
- Find all rows with |date - target_last_year| <= 14 days
- If 2+ rows found: seasonal_analogue = mean of their admissions
- If exactly 1 row: seasonal_analogue = that row's value
- If 0 rows: has_analogue = False
- Short-lag (gap_days <= 28): prediction = 0.5 * last_obs_admissions + 0.5 * seasonal_analogue
- Long-lag (gap_days > 28): prediction = seasonal_analogue
- Fallback: if no rows within 14 days, use last_obs for short-lag and 0.0 for long-lag
- Clip to nonnegative finite.

Applicability: Week-to-week variability in flu admissions (e.g., 4387 vs 2776 between
consecutive weeks) makes a single-point seasonal analogue noisy. Averaging 2-3 nearby
weeks within a 14-day window of the annual analogue date produces a more stable
seasonal reference, reducing MAE variance across forecast origins.

Deviation from parent: The parent selects the single closest row to target_last_year.
This version averages all rows within 14 days of target_last_year, which smooths out
single-week noise (reporting delays, holiday effects) in the seasonal estimate.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs_admissions = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        # Compute target last year date (364 days = 52 weeks, preserves day-of-week)
        target_last_year = target_end_date - pd.Timedelta(days=364)

        # Find all rows within 14 days of target_last_year
        diffs = (history["date"] - target_last_year).abs()
        mask = diffs <= pd.Timedelta(days=14)
        candidate_indices = history.index[mask]

        if len(candidate_indices) >= 1:
            seasonal_analogue = float(
                history.loc[candidate_indices, "admissions"].mean()
            )
            has_analogue = True
        else:
            has_analogue = False

        if gap_days <= 28:
            # Short-lag branch: blend persistence and seasonal naive
            if has_analogue:
                prediction = 0.5 * last_obs_admissions + 0.5 * seasonal_analogue
            else:
                prediction = last_obs_admissions
        else:
            # Long-lag branch: pure seasonal analogue
            if has_analogue:
                prediction = seasonal_analogue
            else:
                prediction = 0.0

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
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
