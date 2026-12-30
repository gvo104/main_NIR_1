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

sample_id: n069. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n033-d001", "hypothesis": "A single seasonal ratio (v_prior_target / v_prior_last) is sensitive to noise in individual weekly observations. Computing the ratio at multiple 7-day offset pairs and taking the median provides a more robust estimate of the seasonal change between the last observation's position and the target's position, reducing variance in the ratio and potentially lowering MAE on the 28 short-lag origins.", "implementation_instructions": "Read history.csv and task.json. Parse dates, coerce admissions to float, sort, drop non-finite. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days > 28: use persistence (prediction = last_value). If lag_days <= 28: for each offset in [0, 7, 14] days, compute candidate_t = target_end_date - 365 days - offset, candidate_l = last_obs_date - 365 days - offset. Find v_t = nearest admissions to candidate_t, v_l = nearest admissions to candidate_l. If both exist and v_l > 0, compute ratio_i = v_t / v_l. Collect all valid ratios. If at least 2 valid ratios exist, use median; if exactly 1, use that ratio; if 0, fall back to persistence. Clamp final ratio to [0.1, 10.0]. prediction = last_value * final_ratio. Clip to nonnegative, check finiteness. Write to ./working/prediction.json. No training, no network, deterministic.", "rationale": "In the short_lag fixed input, the single-point ratio uses 2023-11-25 (701) / 2023-11-11 (462) ≈ 1.52. But the prior-year data at adjacent weeks (e.g., 2023-11-18 = 652) shows the ratio could differ meaningfully depending on which exact week is chosen. A median across offsets 0, 7, 14 days would be less sensitive to any single week's anomaly.", "title": "Multi-point median seasonal ratio for short lags", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "lag_days = 14 <= 28 triggers the multi-point branch; at offset 0 the ratio is 701/462 ≈ 1.52; at least one additional ratio is computed at offset 7 or 14; the median of available ratios is used; prediction = 347 * median_ratio, which is finite and nonnegative"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 362.02016812727044. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Lag-adaptive seasonal ratio forecast for weekly Florida influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 28: use the seasonal ratio mechanism.
  ratio = v_prior_target / v_prior_last
  where v_prior_target is the admissions value at the history date closest to
  (target_end_date - 365 days), and v_prior_last is the admissions value at the
  history date closest to (last_obs_date - 365 days).
  prediction = last_value * ratio (ratio clamped to [0.1, 10.0])
- If lag_days > 28: use persistence (prediction = last_value).
  Rationale: for large gaps the ratio extrapolates across an entire season
  and is unreliable; the last observed value is a safer default.

Fallbacks:
- Empty history or missing file: prediction = 0
- Prior-year references missing or v_prior_last <= 0 (short-lag case): persistence
- All predictions clipped to nonnegative and checked for finiteness.

No training, randomness, or network access required. Runtime is trivial.
"""

import json
import os
import math
import pandas as pd


def find_nearest_value(df, candidate_date):
    """Find the admissions value from the row with date closest to candidate_date.
    Ties broken by earlier date. Returns None if df is empty."""
    if df.empty:
        return None
    distances = (df["date"] - candidate_date).abs()
    min_dist = distances.min()
    candidates = df[distances == min_dist]
    best_row = candidates.sort_values("date").iloc[0]
    return float(best_row["admissions"])


def main():
    # Read input
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    if os.path.exists(history_path):
        df = pd.read_csv(history_path)
    else:
        df = pd.DataFrame(columns=["date", "admissions"])

    # Fallback: if history is empty or missing admissions column, output 0
    if df.empty or "admissions" not in df.columns:
        prediction = 0.0
    else:
        # Parse dates and coerce admissions to float
        df["date"] = pd.to_datetime(df["date"])
        df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

        # Sort by date and drop non-finite rows
        df = df.sort_values("date").reset_index(drop=True)
        df = df.dropna(subset=["date", "admissions"])
        df = df[df["admissions"].apply(math.isfinite)]

        if df.empty:
            prediction = 0.0
        else:
            # Get last observation
            last_row = df.iloc[-1]
            last_date = last_row["date"]
            last_value = float(last_row["admissions"])

            # Compute lag in days
            lag_days = (target_end_date - last_date).days

            if lag_days > 28:
                # Long gap: persistence is safer
                prediction = last_value
            else:
                # Short gap: use seasonal ratio
                candidate_t = target_end_date - pd.Timedelta(days=365)
                candidate_l = last_date - pd.Timedelta(days=365)

                v_prior_target = find_nearest_value(df, candidate_t)
                v_prior_last = find_nearest_value(df, candidate_l)

                if (
                    v_prior_last is not None
                    and v_prior_target is not None
                    and v_prior_last > 0
                ):
                    ratio = v_prior_target / v_prior_last
                    ratio = max(0.1, min(10.0, ratio))
                    prediction = last_value * ratio
                else:
                    # Fallback: persistence
                    prediction = last_value

            # Clip to nonnegative
            prediction = max(0.0, prediction)

    # Ensure it's finite
    if not math.isfinite(prediction):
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
