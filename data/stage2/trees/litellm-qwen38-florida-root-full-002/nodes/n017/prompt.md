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

sample_id: n017. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n007-d001", "hypothesis": "For the 7 origins with 161-203-day lags, the parent's raw prior-year same-week anchor is on average worse than persistence, but it may still carry seasonal direction. Replacing the raw anchor with a damped blend, 0.75*last_value + 0.25*anchor, should reduce large seasonal-anchor errors while retaining a seasonal pull; use persistence if no acceptable anchor exists.", "implementation_instructions": "Read ./input/history.csv and ./input/task.json. Parse target_end_date. Sort history by date and keep rows with finite admissions >= 0; if empty, prediction is 0.0. Let last_date and last_value be the final row. Compute lag_days = (target_end_date - last_date).days using calendar dates, not row offsets. If lag_days <= 28, prediction = last_value. If lag_days > 28: find anchor, the admissions value at the history date closest to target_end_date - 52*7 days, accepting only dates within 14 days. If no anchor is found or anchor is nonfinite, prediction = last_value. Otherwise prediction = 0.75 * last_value + 0.25 * anchor. Clip prediction to >= 0, replace nonfinite with 0, and write a JSON object containing only the prediction number to ./working/prediction.json.", "rationale": "The selected parent has MAE 416.54, worse than the persistence ancestors at 407.74. The released lag counts show 28 short-lag origins and 7 long-lag origins; because the parent uses the same last-value branch for short lags, the regression is consistent with the unshrunken long-lag seasonal branch adding error on the long horizons.", "title": "Damped prior-year anchor for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "lag=203 selects the long branch; the 52-week anchor is 2023-11-18 (652) within tolerance and last=2024-04-27 (266), so prediction=0.75*266+0.25*652=362.5, finite nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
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
