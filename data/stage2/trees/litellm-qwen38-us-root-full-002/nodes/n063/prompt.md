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

sample_id: n063. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n030-d001", "hypothesis": "Using the mean of the last 3 weeks (rather than just the last value) for the ratio numerator, paired with the mean of last year's same 3 weeks for the denominator, reduces sensitivity to single-week noise and produces a more stable seasonal ratio. Expected to reduce MAE on short-lag origins where a single week's value is an outlier relative to the recent trend.", "implementation_instructions": "1. Read task.json for target_end_date; read history.csv and sort by date. 2. Compute lag = (target_end_date - last_observed_date).days. 3. If lag <= 28 (short-lag): (a) Compute last_year_target_date = target_end_date - 364 days. Find LY_target from history (exact, ±7 days). (b) Select the last W = min(3, len(df)) rows from history. Compute recent_avg = mean of their admissions. (c) For each of these W rows, compute ly_date = row_date - 364 days. Find each ly_value from history (exact, ±7 days). (d) If all W ly_values are found and their mean > 0: LY_recent_avg = mean of the W ly_values; prediction = LY_target * (recent_avg / LY_recent_avg). (e) Fallback 1: if fewer than 2 of the W ly_values are found, fall back to the parent's single-ratio method (LY_target * last_value / LY_pos where LY_pos = find_closest(last_observed_date - 364)). (f) Fallback 2: if single-ratio also fails (LY_pos not found or 0), use damped trend (0.4 * OLS_slope * gap + last_value). 4. If lag > 28: retain parent's annual analogue logic unchanged. 5. Clip at 0. If no rows, prediction = 0. Ensure finite.", "rationale": "In the short_lag fixed input, the recent values show a steep convex rise (287, 261, 548, 1070, 1440, 2516). The single-value ratio (2516/2776 = 0.906) may be less stable than a 3-week average ratio, especially when a single week is anomalously high or low relative to its neighbors.", "title": "Multi-week seasonal ratio for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "The multi-week seasonal ratio branch is taken: LY_target (2023-11-25 = 4387) is found, and all 3 corresponding LY positions (2023-10-28, 2023-11-04, 2023-11-11) are found in history with mean > 0. Prediction = 4387 * (mean(1070,1440,2516) / LY_3wk_mean), which is positive and finite, distinct from the parent's single-ratio value of ~3976."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 4946.142151755334. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal ratio for short-lag origins with damped trend fallback and annual analogue for long-lag.

Mechanism:
- Compute lag = (target_end_date - last_observed_date).days.
- If lag <= 28 (short-lag origin):
  1. Compute last_year_target_date = target_end_date - 364 days.
     Search history for a row with date == last_year_target_date (exact) or within ±7 days.
     Take its admissions value as LY_target.
  2. Compute last_year_pos_date = last_observed_date - 364 days.
     Search history for a row with date == last_year_pos_date (exact) or within ±7 days.
     Take its admissions value as LY_pos.
  3. If both LY_target and LY_pos are found and LY_pos > 0:
     prediction = LY_target * (last_value / LY_pos). Clip at 0.
  4. Fallback: if either LY_target or LY_pos is not found, or LY_pos == 0,
     use damped trend (0.4 * OLS_slope * gap_days + last_value, clipped at 0).
- If lag > 28 (long-lag origin): retain annual analogue fallback chain unchanged
  (exact 364-day match, ±7 days, same-month±1 prev-year median, last-52 median).
- If no rows at all: prediction = 0.

Rationale: During the rising phase of flu season the trajectory is convex (accelerating),
so a linear trend under-predicts the 14-day-ahead target. Using last year's seasonal
shape as a template—scaled by the ratio of the current last observed value to the same
calendar position last year—captures the non-linear shape and should reduce MAE.

Control check: target_end_date=2024-11-23, last_observed_date=2024-11-09, last_value=2516.
last_year_target_date = 2023-11-25 → LY_target=4387
last_year_pos_date = 2023-11-11 → LY_pos=2776
prediction = 4387 * (2516/2776) ≈ 3975.7 (in expected range [3500, 4500])
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_value(df, target_date, max_offset_days=7):
    """Find the admissions value for a date matching target_date exactly or within ±max_offset_days."""
    # Exact match
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # Within ±max_offset_days
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=max_offset_days)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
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
        prediction = 0.0
    else:
        last_observed_date = df.iloc[-1]["date"]
        last_value = float(df.iloc[-1]["admissions"])
        lag = (target_end_date - last_observed_date).days

        if lag <= 28:
            # Short-lag: seasonal ratio
            last_year_target_date = target_end_date - pd.Timedelta(days=364)
            last_year_pos_date = last_observed_date - pd.Timedelta(days=364)

            LY_target = find_closest_value(df, last_year_target_date)
            LY_pos = find_closest_value(df, last_year_pos_date)

            if LY_target is not None and LY_pos is not None and LY_pos > 0:
                prediction = LY_target * (last_value / LY_pos)
                prediction = max(0.0, prediction)
            else:
                # Fallback: damped trend
                n = min(6, len(df))
                if n < 3:
                    prediction = last_value
                else:
                    recent = df.tail(n).reset_index(drop=True)
                    first_date = recent.iloc[0]["date"]
                    x = (recent["date"] - first_date).dt.days.values.astype(float)
                    y = recent["admissions"].values.astype(float)
                    slope, intercept = np.polyfit(x, y, 1)
                    gap_days = float((target_end_date - last_observed_date).days)
                    prediction = last_value + 0.4 * slope * gap_days
                    prediction = max(0.0, prediction)
        else:
            # Long-lag: annual analogue with fallback chain
            analogue_date = target_end_date - pd.Timedelta(days=364)

            # Fallback 1: Exact match
            exact = df[df["date"] == analogue_date]
            if len(exact) > 0:
                prediction = float(exact.iloc[0]["admissions"])
            else:
                # Fallback 2: Closest date within ±7 days
                date_diffs = (df["date"] - analogue_date).abs()
                mask = date_diffs <= pd.Timedelta(days=7)
                candidates = df[mask]
                if len(candidates) > 0:
                    closest_idx = date_diffs[mask].idxmin()
                    prediction = float(df.loc[closest_idx, "admissions"])
                else:
                    # Fallback 3: Median of same month ±1 month in previous year
                    target_month = target_end_date.month
                    prev_year = target_end_date.year - 1
                    months_in_range = set()
                    for offset in [-1, 0, 1]:
                        m = (target_month + offset - 1) % 12 + 1
                        months_in_range.add(m)

                    mask3 = (df["date"].dt.month.isin(months_in_range)) & (
                        df["date"].dt.year == prev_year
                    )
                    candidates3 = df[mask3]
                    if len(candidates3) > 0:
                        prediction = float(candidates3["admissions"].median())
                    else:
                        # Fallback 4: Median of last 52 rows
                        last52 = df.tail(52)
                        prediction = float(last52["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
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
