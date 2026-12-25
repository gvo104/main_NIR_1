# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n050. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n024-d000", "hypothesis": "For gap <=28, a recency- and denominator-weighted median of all current-season week-over-year ratios should retain the current season's scale better than the parent's [last_ratio,1,prev_ratio] median, reducing over-shrinkage and lowering MAE on the 28 short-lag origins when last-year denominators are moderate or small.", "implementation_instructions": "Required inputs: ./input/task.json and ./input/history.csv. Sort history by date; use only released rows; if empty, write 0. Compute last_date, last_val, gap_days=(target_end_date-last_date).days. If gap_days<=28: anchor = admissions value closest to target_end_date-364 days. For each of the last up to 8 rows (d_i,y_i), find the closest history date to d_i-364 days; if that last-year value y_ly>0, compute r_i=y_i/y_ly and age_weeks=(last_date-d_i).days/7; set weight w_i=exp(-age_weeks/2.0)*min(y_ly,100.0)/100.0 and clip r_i to [0.25,4.0]. If valid ratios exist and fewer than 3, add prior ratio 1.0 with weight 0.25. Use weighted median: sort by ratio, cumulative weight, select first ratio with cumulative >=0.5*total weight. If no valid ratio, ratio=1.0. seasonal_pred=anchor*ratio; if anchor missing or <=0, seasonal_pred=last_val. prediction=sqrt(max(seasonal_pred,0)*max(last_val,1)). If gap_days>28, keep the parent long-lag value closest to target_end_date-364. Force finite nonnegative and write.", "rationale": "The fixed short_lag case has gap 14 and a clear current ratio 55/88=0.625 from 2024-11-09 to 2023-11-11, while the seasonal anchor is 178 on 2023-11-25; the parent's forced 1.0 prior can push the ratio toward 1 even when the latest year-over-year ratio is stable.", "title": "Recency-weighted multi-week seasonal ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "gap 14 enters short branch; 2024-11-09 value 55 and 2023-11-11 value 88 produce ratio 0.625 in the ratio pool, and 2023-11-25 value 178 is the seasonal anchor, so prediction is sqrt(178*ratio*55) with ratio derived from that pool."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 337.5988095640602. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Stabilized short-lag seasonal ratio with geometric mean persistence blend.

Mechanism:
  - If gap between last observed date and target_end_date <= 28 days (short-lag branch):
    1. target_last_year = target_end_date - 364 days
    2. seasonal_val = admissions closest to target_last_year
    3. recent_last_year = admissions closest to last_date - 364 days
    4. last_ratio = last_val / recent_last_year (or 1.0 if recent_last_year <= 0)
    5. prev_current = admissions closest to last_date - 7 days
    6. prev_last_year = admissions closest to (prev_current_date - 364 days)
    7. prev_ratio = prev_current / prev_last_year (if prev_last_year > 0)
    8. Build list [last_ratio, 1.0], append prev_ratio if available
    9. Clip each ratio to [0.25, 4.0]
    10. robust_ratio = median (average of middle two if even count)
    11. seasonal_pred = seasonal_val * robust_ratio
    12. prediction = sqrt(max(seasonal_pred, 0) * max(last_val, 1))
  - If gap > 28 days (long-lag branch): seasonal naive (value closest to target_end_date - 364 days).

Applicability:
  - Short gaps (<= 28 days): The median-based robust ratio shrinks noisy year-over-year
    ratios toward 1.0, reducing tail errors when last-year counts are low and the
    raw ratio is unstable. The geometric mean with persistence then provides a
    conservative blend.
  - Long gaps (> 28 days): Anchor to same calendar period last year (seasonal naive).

Deviation from parent: Replaces the raw last_ratio with a robust median of
[last_ratio, 1.0, prev_ratio] (clipped to [0.25, 4.0]), which stabilizes the
seasonal-ratio component against noisy single-week comparisons.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Handle empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag branch: stabilized seasonal ratio with geometric mean
        target_last_year = target_end_date - pd.Timedelta(days=364)

        # Find observation closest to target_last_year
        diffs_seasonal = (df["date"] - target_last_year).abs()
        idx_seasonal = diffs_seasonal.idxmin()
        seasonal_val = float(df["admissions"].iloc[idx_seasonal])

        # Find observation closest to last_date - 364 days
        last_obs_last_year = last_date - pd.Timedelta(days=364)
        diffs_recent = (df["date"] - last_obs_last_year).abs()
        idx_recent = diffs_recent.idxmin()
        recent_last_year = float(df["admissions"].iloc[idx_recent])

        # Compute last_ratio
        if recent_last_year > 0:
            last_ratio = last_val / recent_last_year
        else:
            last_ratio = 1.0

        # Compute prev_ratio
        prev_current_date = last_date - pd.Timedelta(days=7)
        diffs_prev = (df["date"] - prev_current_date).abs()
        idx_prev = diffs_prev.idxmin()
        prev_current = float(df["admissions"].iloc[idx_prev])
        prev_current_actual_date = df["date"].iloc[idx_prev]

        prev_last_year_date = prev_current_actual_date - pd.Timedelta(days=364)
        diffs_prev_ly = (df["date"] - prev_last_year_date).abs()
        idx_prev_ly = diffs_prev_ly.idxmin()
        prev_last_year = float(df["admissions"].iloc[idx_prev_ly])

        # Build ratio list with unit prior
        ratio_list = [last_ratio, 1.0]
        if prev_last_year > 0:
            prev_ratio = prev_current / prev_last_year
            ratio_list.append(prev_ratio)

        # Clip each ratio to [0.25, 4.0]
        ratio_list = [max(0.25, min(4.0, r)) for r in ratio_list]

        # Compute median (average of middle two if even count)
        ratio_list_sorted = sorted(ratio_list)
        n = len(ratio_list_sorted)
        if n % 2 == 1:
            robust_ratio = ratio_list_sorted[n // 2]
        else:
            robust_ratio = (
                ratio_list_sorted[n // 2 - 1] + ratio_list_sorted[n // 2]
            ) / 2.0

        # Seasonal prediction using robust ratio
        seasonal_pred = seasonal_val * robust_ratio

        # Geometric mean with persistence
        prediction = (max(seasonal_pred, 0.0) * max(last_val, 1.0)) ** 0.5
    else:
        # Long-lag branch: seasonal naive
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        prediction = float(df["admissions"].iloc[idx])

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = last_val if np.isfinite(last_val) else 0.0
    prediction = max(0.0, float(prediction))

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
