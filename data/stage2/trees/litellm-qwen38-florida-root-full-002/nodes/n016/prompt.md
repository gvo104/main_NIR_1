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

sample_id: n016. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n007-d000", "hypothesis": "At 14-day forecast origins, pure persistence captures the current level but discards seasonal acceleration visible in prior-year matching dates. Scaling the last observation by a damped 52-week ratio (prior target week / prior last week) should reduce MAE on the 28 short-lag origins when both prior-year anchors exist and the ratio is not extreme; fall back to persistence otherwise.", "implementation_instructions": "Read ./input/history.csv and ./input/task.json. Parse target_end_date. Sort history by date and keep rows with finite admissions >= 0; if empty, prediction is 0.0. Let last_date and last_value be the final row. Compute lag_days = (target_end_date - last_date).days using calendar dates, not row offsets. If lag_days <= 28: find A_t, the admissions value at the history date closest to target_end_date - 52*7 days, accepting only dates within 7 days; find A_l, the admissions value at the history date closest to last_date - 52*7 days, accepting only dates within 7 days. If A_l is missing, nonfinite, or <= 0, prediction = last_value. If A_t is missing or nonfinite, prediction = last_value. Otherwise ratio = A_t / A_l; if 0.5 <= ratio <= 2.0, prediction = last_value * (1 + 0.5 * (ratio - 1)); otherwise prediction = last_value. If lag_days > 28, prediction = last_value for this direction. Clip prediction to >= 0, replace nonfinite with 0, and write a JSON object containing only the prediction number to ./working/prediction.json.", "rationale": "The fixed short_lag input shows a sharp recent increase from 2024-11-02 (101) to 2024-11-09 (347), while the matching prior-year rows move from 2023-11-11 (462) to 2023-11-25 (701), a seasonal ramp that last-value persistence underweights.", "title": "Damped seasonal-ratio persistence for short-lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "lag=14 selects the short branch; A_l=2023-11-11 (462) and A_t=2023-11-25 (701) are within 7 days of the 52-week anchors, last=2024-11-09 (347), ratio=1.517 in bounds, prediction=347*(1+0.5*(701/462-1)) ~436.8."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 416.54285714285714. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Lag-regime hybrid forecast for weekly Florida influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days
- If lag_days <= 28: use persistence (last observed value)
- If lag_days > 28: find the nearest history date to (target_end_date - 365 days);
  if that date is within 28 days of the prior-year anchor, use its admissions;
  otherwise fallback to last_value.

Applicability: Preserves short-lag accuracy via persistence while reducing
repeated-stale-forecast error on long lags by anchoring to the prior-year
seasonal value. The 28-day threshold separates the regime where the last
observation is still recent from the regime where it is months stale.

Deviation: None from the selected direction.
"""

import json
import os
import math
import pandas as pd
from datetime import datetime, timedelta


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    if os.path.exists(history_path):
        df = pd.read_csv(history_path, parse_dates=["date"])
    else:
        df = pd.DataFrame(columns=["date", "admissions"])

    if df.empty or "admissions" not in df.columns:
        prediction = 0.0
    else:
        # Sort by date and retain only finite nonnegative admissions
        df = df.sort_values("date").reset_index(drop=True)
        df = df[
            df["admissions"].apply(
                lambda x: isinstance(x, (int, float)) and math.isfinite(x) and x >= 0
            )
        ].reset_index(drop=True)

        if df.empty:
            prediction = 0.0
        else:
            last_date = df["date"].iloc[-1]
            last_value = float(df["admissions"].iloc[-1])

            lag_days = (target_end_date - last_date).days

            if lag_days <= 28:
                # Short-lag regime: persistence
                prediction = last_value
            else:
                # Long-lag regime: seasonal prior-year anchor
                target_prior = target_end_date - timedelta(days=365)

                # Compute absolute timedelta from each history date to target_prior
                date_diffs = (df["date"] - target_prior).abs()
                min_diff = date_diffs.min()

                if min_diff <= timedelta(days=28):
                    # Nearest prior-year observation is close enough
                    closest_idx = date_diffs.idxmin()
                    prediction = float(df["admissions"].iloc[closest_idx])
                else:
                    # No suitable prior-year anchor; fallback to persistence
                    prediction = last_value

        # Clip to nonnegative
        prediction = max(0.0, prediction)

    # Ensure finite
    if not math.isfinite(prediction):
        prediction = 0.0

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
