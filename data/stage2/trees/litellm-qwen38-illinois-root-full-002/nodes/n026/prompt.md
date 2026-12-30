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

sample_id: n026. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n012-d000", "hypothesis": "For short-lag origins, projecting the last observation along last year's seasonal trajectory (ratio of last-year target to last-year same-position) captures the epidemic's expected growth or decline shape, reducing MAE when the epidemic is in a trend phase. Expected effect: improves accuracy during growth/decline phases by encoding the seasonal shape rather than assuming flat persistence.", "implementation_instructions": "Read task.json and history.csv as in the parent. Compute target_lag_days = (target_end_date - last_obs_date).days. If target_lag_days <= 14: (1) Compute target_minus_1yr = target_end_date - 365 days. (2) Find the observation in history closest to (last_obs_date - 365 days) within ±10 days; call its value ly_same. (3) Find the observation closest to target_minus_1yr within ±10 days; call its value ly_target. (4) If ly_same > 0 and ly_target is found: prediction = last_obs * (ly_target / ly_same). (5) Fallback: if ly_same is 0, not found, or n_rows < 53, use pure persistence (last_obs). If target_lag_days > 14: use the parent's seasonal analogue logic unchanged. Clip to [0, inf]. Fallback to 0.0 if history is empty.", "rationale": "In the short_lag fixed input, recent values show clear growth (2,1,5,12,27,34) while last year at the same position was 54 and at the target position was 102 (ratio ~1.89). Pure persistence (34) ignores this seasonal acceleration; the ratio method would predict ~64, better reflecting the expected trajectory.", "title": "Seasonally-scaled persistence (ratio method)", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Ratio method activates: last_obs=34 (2024-11-09), ly_same=54 (2023-11-11), ly_target=102 (2023-11-25). Prediction = 34*(102/54) ≈ 64.3, significantly above the parent's 34."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 265.0857142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Last-observation persistence with seasonal fallback.

Mechanism:
  - Compute target_lag_days = (target_end_date - last_obs_date).days.
  - If target_lag_days <= 14: prediction = last observed admissions (persistence).
    This captures the current epidemic state during trend phases.
  - Else: prediction = seasonal_analogue, computed as:
    - If n_rows < 53: median of observations in the same calendar month ±1.
    - Otherwise: find the observation closest to (target_end_date - 365 days)
      within ±14 days; if found, use its value. If not, mean of 3 nearest.
  - Clip to [0, inf]. Fallback to 0.0 if history is empty.

Applicability:
  - For short-lag origins (≤14 days, ~28/35 origins), the last observation is a
    strong signal of current epidemic state, especially during growth/decline.
  - For long-lag origins (>14 days, ~7/35 origins), the last observation is stale
    (5-6 months), so seasonal analogy provides a better estimate.

Deviation from parent:
  - The parent used a linear blend between recent_level (mean of last 4) and
    seasonal_analogue. This direction replaces the blend with a hard switch:
    pure persistence for short lags, pure seasonal for long lags.
  - The recent_level is replaced by the single last observation rather than
    a 4-week mean, which better captures trending behavior.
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

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 14:
            # Persistence: use the last observed value directly
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Seasonal analogue
            if n_rows < 53:
                # Fallback for short history: median of same calendar month ±1
                target_month = target_end_date.month
                months_in_range = {
                    ((target_month - 1) % 12) + 1,
                    target_month,
                    ((target_month + 1) % 12) + 1,
                }
                mask = df["date"].dt.month.isin(months_in_range)
                if mask.sum() > 0:
                    prediction = float(df.loc[mask, "admissions"].median())
                else:
                    prediction = float(df["admissions"].median())
            else:
                # Main mechanism: find observation closest to target_end_date - 365 days
                target_minus_1yr = target_end_date - pd.Timedelta(days=365)
                date_diffs = (df["date"] - target_minus_1yr).abs()
                closest_idx = date_diffs.idxmin()
                closest_diff = date_diffs[closest_idx]

                if closest_diff <= pd.Timedelta(days=14):
                    prediction = float(df.loc[closest_idx, "admissions"])
                else:
                    # No observation within ±14 days: mean of 3 nearest
                    n_nearest = min(3, n_rows)
                    nearest_indices = date_diffs.nsmallest(n_nearest).index
                    prediction = float(df.loc[nearest_indices, "admissions"].mean())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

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
