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

sample_id: n033. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n015-d001", "hypothesis": "Averaging all history rows within 14 days of the annual analogue date reduces single-week noise (reporting delays, holiday effects) in the seasonal estimate. The large week-to-week variability visible in the calendar rows (4387 vs 2776, a 58% swing) indicates that a single-point analogue is noisy; averaging 2-3 nearby weeks produces a more stable seasonal reference. Expected to reduce MAE variance across origins.", "implementation_instructions": "1. Read task.json and history.csv as in parent. 2. Compute gap_days and target_last_year = target_end_date - 364 days. 3. Find all rows with |date - target_last_year| <= 14 days. 4. If 2+ rows found: seasonal_analogue = mean of their admissions. If exactly 1 row: seasonal_analogue = that row's value (same as parent). If 0 rows: has_analogue = False. 5. For short-lag (gap <= 28): prediction = 0.5 * last_obs + 0.5 * seasonal_analogue (same 50/50 blend as parent, only the analogue computation changes). 6. For long-lag (gap > 28): prediction = seasonal_analogue. 7. Fallback: if no rows within 14 days, use last_obs for short-lag and 0.0 for long-lag (same as parent). 8. Clip to nonnegative finite.", "rationale": "The short_lag calendar rows show 2023-11-25 (4387) and 2023-11-11 (2776), a 1611-admission difference between weeks 2 apart. This magnitude of week-to-week variation means the single-row analogue the parent selects could easily be an outlier. Averaging nearby weeks provides a more robust central tendency for the seasonal component.", "title": "Multi-Week Seasonal Analogue Averaging", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2023-11-11"], "expected": "The seasonal analogue must be the mean of all rows within 14 days of 2023-11-25. Since both 2023-11-25 (4387) and 2023-11-11 (2776) fall within this window, the analogue is strictly between 2776 and 4387, and the final prediction is strictly between 0.5*2516+0.5*2776=2646 and 0.5*2516+0.5*4387=3451.5."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5423.442857142857. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Equal-Weight Blend of Persistence and Seasonal Naive for weekly US influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_obs_date).days
- Find the annual analogue: the row in history closest to (target_end_date - 364 days).
- Short-lag (gap_days <= 28): prediction = 0.5 * last_obs_admissions + 0.5 * analogue_admissions
- Long-lag (gap_days > 28): prediction = analogue_admissions
- Fallback: if no analogue row exists within 28 days of target_end_date - 364 days,
  use last_obs_admissions for short-lag and 0.0 for long-lag.
- Clip to nonnegative.

Applicability: This hedge between the current level (persistence) and the seasonal
analogue (year-over-year) avoids over-extrapolation of a spurious trend that Holt's
method produces. The persistence baseline (MAE 6332) is more reliable than Holt's
extrapolation (MAE 10488), and blending with the seasonal naive adds the year-over-year
signal that persistence alone discards.

Deviation from parent: Replaces Holt's double exponential smoothing with a simple
equal-weight blend of the last observation and the annual analogue. The long-lag
branch (pure annual analogue) is preserved from the parent.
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

        # Find annual analogue: closest row to target_end_date - 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (history["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        min_diff_days = diffs.loc[idx].days

        if min_diff_days <= 28:
            analogue_admissions = float(history["admissions"].iloc[idx])
            has_analogue = True
        else:
            has_analogue = False

        if gap_days <= 28:
            # Short-lag branch: blend persistence and seasonal naive
            if has_analogue:
                prediction = 0.5 * last_obs_admissions + 0.5 * analogue_admissions
            else:
                prediction = last_obs_admissions
        else:
            # Long-lag branch: pure annual analogue
            if has_analogue:
                prediction = analogue_admissions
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
