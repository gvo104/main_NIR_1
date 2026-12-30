# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n049. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n023-d001", "hypothesis": "For long-lag origins (lag > 30 days), the ratio assumption (current/prior-year ratio at the base date equals the ratio at the target date) is unreliable because seasonal dynamics change over 4-29 weeks. The prior-year target value (T_1) is a more stable seasonal anchor. Blending T_1 with the ratio-scaled value at 50/50 for long-lag origins should reduce error on the 7 long-lag origins while preserving the ratio approach for the 28 short-lag origins where it works well.", "implementation_instructions": "1. Load task.json and history.csv. 2. Find d0, v0 as in parent. 3. Compute lag_days = (target_end_date - d0).days. 4. Compute T_1 = nearest row to (target_end_date - 1 year), windows (7,14,21). 5. Compute L_1 = nearest row to (d0 - 1 year), windows (7,14,21). 6. If T_1 found and L_1 found and L_1 > 0: r = T_1/L_1, clip to [0.25,4]. ratio_pred = max(0, v0 * r). 7. If lag_days <= 30: prediction = ratio_pred. 8. If lag_days > 30 and T_1 found: prediction = 0.5 * ratio_pred + 0.5 * T_1. 9. Fallback if T_1 missing but ratio available: prediction = ratio_pred. 10. Fallback if neither: prediction = max(0, v0). 11. No history: prediction = 0. 12. Ensure finite nonnegative. Write to ./working/prediction.json.", "rationale": "In the long_lag fixed input, v0=150 (2024-04-27, spring decline) and T_1=373 (2023-11-18, peak flu). The ratio approach gives 150*(373/110)≈509, assuming the current season is 1.36x last year at the base date and that ratio persists to November. The prior-year level 373 ignores the current season's strength. A 50/50 blend (~441) hedges between these two estimates, reducing sensitivity to either assumption being wrong.", "title": "Lag-adaptive blend: prior-year target level for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "d0=2024-04-27 (v0=150), T_1=373 at 2023-11-18, L_1=110 at 2023-04-29. lag=203>30. ratio_pred=150*(373/110)≈508.6. prediction=0.5*508.6+0.5*373≈440.8, between T_1 and ratio_pred."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 479.80280796246683. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-year seasonal ratio averaging for Texas influenza hospital admissions.

Mechanism: For each year_offset in [1, 2]:
- Compute target_y = target_end_date - year_offset years
- Compute d0_y = d0 - year_offset years
- Find T_y = nearest row to target_y (windows 7, 14, 21)
- Find L_y = nearest row to d0_y (same windows)
- If both found and L_y > 0, compute r_y = T_y / L_y

Collect all valid r_y values. If count >= 1: r_avg = mean of valid r_y values.
Clip r_avg to [0.25, 4]. prediction = max(0, v0 * r_avg).

Fallbacks: if no valid ratio from any year, fall back to parent's single-year logic
(use T_1 directly if available, else v0, else 0). If no history, predict 0.

Rationale: Averaging ratios from up to 2 prior years provides a more robust
estimate of the year-over-year seasonal shape, reducing the impact of any
single year's atypical pattern. This is especially beneficial on long-lag
origins where the ratio is large and a single year's noise is amplified by the level.

No material deviation from the selected planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_row(df, target_date, windows=(7, 14, 21)):
    """Find the nearest row to target_date, expanding window if needed.
    Ties broken by later date. Returns the row (as a Series) or None."""
    for w in windows:
        mask = (df["date"] >= target_date - pd.Timedelta(days=w)) & (
            df["date"] <= target_date + pd.Timedelta(days=w)
        )
        candidates = df[mask]
        if len(candidates) > 0:
            distances = (candidates["date"] - target_date).abs()
            min_dist = distances.min()
            tied = candidates[distances == min_dist]
            return tied.iloc[-1]
    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Find latest non-missing row (d0, v0)
    d0 = None
    v0 = None
    for i in range(len(df) - 1, -1, -1):
        val = df["admissions"].iloc[i]
        if pd.notna(val):
            d0 = df["date"].iloc[i]
            v0 = float(val)
            break

    if d0 is None:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Multi-year seasonal ratio averaging
    ratios = []
    t_1_row = None  # Store T_1 for fallback

    for year_offset in [1, 2]:
        target_y = target_end_date - pd.DateOffset(years=year_offset)
        d0_y = d0 - pd.DateOffset(years=year_offset)

        t_row = find_nearest_row(df, target_y)
        l_row = find_nearest_row(df, d0_y)

        if year_offset == 1:
            t_1_row = t_row

        if (
            t_row is not None
            and pd.notna(t_row["admissions"])
            and l_row is not None
            and pd.notna(l_row["admissions"])
            and float(l_row["admissions"]) > 0
        ):
            T = float(t_row["admissions"])
            L = float(l_row["admissions"])
            r = T / L
            ratios.append(r)

    if len(ratios) >= 1:
        r_avg = float(np.mean(ratios))
        r_avg = max(0.25, min(4.0, r_avg))
        prediction = max(0.0, v0 * r_avg)
    else:
        # Fallback: if T_1 available but L_1 missing, use T_1 directly
        if t_1_row is not None and pd.notna(t_1_row["admissions"]):
            prediction = max(0.0, float(t_1_row["admissions"]))
        elif v0 is not None and np.isfinite(v0):
            prediction = max(0.0, v0)
        else:
            prediction = 0.0

    # Ensure finite nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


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
