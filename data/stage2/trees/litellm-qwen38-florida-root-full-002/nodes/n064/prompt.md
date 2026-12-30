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

sample_id: n064. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n031-d000", "hypothesis": "The parent's alpha=0.5 gives excessive weight to older observations, diluting the strong signal in the last value. With alpha=0.9, the effective memory is ~1.1 weeks, making the forecast nearly equal to the last observation with minimal smoothing. Expected MAE improvement from ~551 toward ~408 (persistence baseline) because the short-lag branch will track the last value much more closely.", "implementation_instructions": "Read history.csv and task.json as in the parent. Parse dates, coerce admissions to float, sort chronologically, drop non-finite rows. Compute gap = (target_end_date - last_date).days. If gap > 28: prediction = last_value (persistence, unchanged). If gap <= 28: apply simple exponential smoothing with alpha=0.9 over all observations in chronological order (S[0]=values[0], S[t]=0.9*values[t]+0.1*S[t-1]). prediction = S[-1]. Clip to max(0, prediction). Fallback: if history empty or single row, use that value or 0. If no finite values, output 0.", "rationale": "Pure persistence (n002) achieves MAE 407.74 while the parent's alpha=0.5 ES achieves 550.996. The 28 short-lag origins dominate the MAE, and the ES level with alpha=0.5 systematically under-weights the most recent observation relative to what the data supports.", "title": "High-alpha exponential smoothing (alpha=0.9)", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Forecast should be between 300 and 350 (close to last value 347), specifically S ≈ 0.9*347 + 0.1*S_prev where S_prev≈105, giving ≈322. This is much closer to 347 than the parent's ~223."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 550.9961599673436. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Exponential smoothing level for short-lag origins, persistence for long-lag origins.

Mechanism:
  - Compute the staleness gap (days between last observed date and target_end_date).
  - If gap > 28: use the last observed value (persistence). The seasonal anchor
    used by the parent was found to be unreliable for long lags.
  - If gap <= 28: apply simple exponential smoothing (alpha=0.5) over all
    observations in chronological order. The smoothed level S at the last
    observation is the forecast. This partially absorbs single-week noise
    while remaining responsive to the current trend.

Applicability: For short-lag origins (14-day gap typical), the smoothed level
is more robust than the raw last value because it incorporates recent history
with geometrically decaying weights, reducing forecast variance without
sacrificing trend responsiveness.

Deviation from direction: None. Implemented exactly as specified.
"""

import json
import os
import math
import pandas as pd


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
        elif len(df) == 1:
            prediction = float(df["admissions"].iloc[0])
        else:
            # Compute last_date and last_value
            last_date = df["date"].iloc[-1]
            last_value = float(df["admissions"].iloc[-1])

            # Compute gap in days
            gap = (target_end_date - last_date).days

            if gap > 28:
                # Persistence: use last observed value
                prediction = last_value
            else:
                # Simple exponential smoothing with alpha=0.5
                alpha = 0.5
                values = df["admissions"].values
                S = float(values[0])
                for t in range(1, len(values)):
                    S = alpha * float(values[t]) + (1.0 - alpha) * S
                prediction = S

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
