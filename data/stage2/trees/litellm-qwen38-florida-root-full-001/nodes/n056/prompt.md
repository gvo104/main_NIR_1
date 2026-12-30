# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n056. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n027-d000", "hypothesis": "Averaging admissions over 2-3 weeks centered on the analogue date (target_end_date - 364d) reduces the variance of the seasonal signal. When a single week is an outlier (e.g., a spike or dip), the smoothed analogue provides a more representative seasonal level. Expected benefit: lower MAE primarily in short-lag origins where the analogue contributes 30% of the forecast, and in long-lag origins where it contributes 90%.", "implementation_instructions": "1. Read history.csv and task.json as in the parent. 2. Compute analogue_date = target_end_date - 364 days. 3. Find all rows in history where |date - analogue_date| <= 14 days. 4. If 2+ rows found: smoothed_analogue = mean of their admissions values. If exactly 1 row: smoothed_analogue = that row's value. If 0 rows within 21 days: fall back to persistence (same as parent). 5. Compute lag_days and persistence as in parent. 6. Apply the same blend weights: short lag (<=28d): 0.7*persistence + 0.3*smoothed_analogue; long lag (>28d): 0.1*persistence + 0.9*smoothed_analogue. 7. Clip to >= 0, check finite. Fallback: if fewer than 2 rows in history, output 0.0.", "rationale": "The raw annual analogue alone achieves MAE 667.29, far worse than persistence (407.74), indicating high variance in the single-point analogue. The blend (357.78) benefits from the analogue's seasonal signal but inherits its noise. In the short_lag fixed input, the analogue at 2023-11-25 is 701 while the adjacent week 2023-11-11 is 462—a 34% difference that a single point captures arbitrarily.", "title": "Multi-week smoothed annual analogue", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2023-11-11"], "expected": "Smoothed analogue = mean(701, 462) = 581.5 (both within 14d of analogue_date 2023-11-25). Prediction = 0.7*347 + 0.3*581.5 ≈ 417.3, lower than parent's 453.2."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 357.7771428571429. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-adaptive persistence-analogue blend for weekly Florida influenza hospital admissions.

Mechanism:
1. Compute the lag: lag_days = (target_end_date - last_obs_date).days
2. Compute persistence: the last observed admissions value.
3. Compute the annual analogue: the admissions value at the calendar position
   one year (364 days) before target_end_date, preserving day-of-week.
4. Blend based on lag:
   - Short lag (<= 28 days): 0.7 * persistence + 0.3 * analogue
   - Long lag (> 28 days): 0.1 * persistence + 0.9 * analogue

Applicability: In short-lag regimes (14-day lag), the last observation is a strong
predictor of the next week's value, and the annual analogue introduces noise from
year-to-year variation. In long-lag regimes (up to 203 days), the last observation
is from a completely different season (e.g., spring tail of flu season) and carries
almost no information about the target period (e.g., peak flu season in Nov-Dec).
Reducing its weight to 0.1 lets the seasonal analogue dominate.

Fallbacks:
- If no row within 21 days of analogue_date exists, use persistence.
- If len(df) < 2, use 0.0.
- If prediction is not finite or negative, clip to 0.0.

Deviation from parent: Changed long-lag blend weights from 0.3/0.7 to 0.1/0.9
to reduce the downward bias from stale spring observations when targeting peak
flu season.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json for target_end_date
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    # Fallback: insufficient history
    if n_rows < 2:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Step 2: Compute lag
    last_obs_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    # Step 3: Persistence
    persistence = float(df["admissions"].iloc[-1])

    # Step 4: Annual analogue (target_end_date - 364 days, preserving day-of-week)
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Find the row in history with date closest to analogue_date
    date_diffs = (df["date"] - analogue_date).abs()
    min_diff_idx = int(date_diffs.idxmin())
    min_diff_days = date_diffs.iloc[min_diff_idx].days
    analogue_value = float(df.loc[min_diff_idx, "admissions"])

    # Fallback: if no row within 21 days of analogue_date, use persistence
    if min_diff_days > 21:
        prediction = persistence
    else:
        # Step 5: Blend based on lag
        if lag_days <= 28:
            prediction = 0.7 * persistence + 0.3 * analogue_value
        else:
            prediction = 0.1 * persistence + 0.9 * analogue_value

    # Safety check
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = max(0.0, persistence)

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
