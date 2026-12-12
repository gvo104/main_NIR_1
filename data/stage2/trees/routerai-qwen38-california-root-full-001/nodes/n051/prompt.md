# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n051. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n024-d001", "hypothesis": "For long-lag origins (gap 161-203d), the single observation nearest to target_end_date - 364d is more precisely seasonally aligned than the median of a ±14d window, which can mix observations from different phases of the seasonal curve. Additionally, if a second prior-year anchor (target_end_date - 728d) is available, a damped year-over-year ratio can capture whether flu intensity is trending up or down, improving the baseline.", "implementation_instructions": "Read task.json and history.csv. Compute gap_days. If gap_days <= 28: prediction = last_obs_val (persistence). If gap_days > 28: (1) cand1 = target_end_date - 364d; find the single observation with date closest to cand1 (min absolute day difference). Let v1 = its admissions value. (2) cand2 = target_end_date - 728d; find the single observation closest to cand2. If found and v2 > 0, compute ratio = v1 / v2; damped_ratio = 1.0 + 0.3 * (ratio - 1.0); prediction = v1 * damped_ratio. If cand2 not found or v2 == 0, prediction = v1. (3) If no observation within 60 days of cand1, fall back to median of all observations within ±28d of cand1; if still none, overall median. Clamp to max(0, prediction). Ensure finite.", "rationale": "The parent's long-lag branch uses median of ±14d around the prior-year candidate. For the long_lag fixed input, the two calendar rows are 2023-11-18 (360, 7 days from candidate 2023-11-16) and 2023-04-29 (26, far away). The median of the ±14d window would be 360 (single point). Using the single nearest observation gives the same value here but is more robust when the window captures multiple points from different seasonal phases across other origins.", "title": "Long-lag: nearest prior-year observation with damped YoY adjustment", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "gap_days = 203 > 28 so long-lag branch is taken. cand1 = 2023-11-16; nearest prior-year observation is 2023-11-18 with value 360 (v1=360). The prediction should be 360.0 or a small damped adjustment thereof if a 728d anchor exists in the 83-row history."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 567.0522448979591. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Linear trend extrapolation for short-lag origins in weekly CA influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_observation_date).days
- If gap_days <= 28: take the last min(6, len(df)) rows. Assign x = 0, 1, ..., n-1
  and y = admissions. Fit a linear regression (np.polyfit degree 1) to get slope
  and intercept. Compute x_target = (target_end_date - first_selected_date).days / 7.0.
  prediction = slope * x_target + intercept, clamped to max(0, prediction).
  If n < 2, fall back to the last observation value.
- If gap_days > 28: use seasonal median logic (cand = target_end_date - 364d,
  median of rows within ±14d, fallback to ±28d, then overall median).

Applicability: For short-lag origins (gap <= 28 days), recent trend direction
provides signal beyond the single last observation. During rising or falling phases
of the flu season, linear extrapolation to target_end_date reduces MAE versus pure
persistence. For long-lag origins (gap > 28 days), the prior-year same-week window
provides a seasonally relevant baseline.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        last_obs_val = float(df.iloc[-1]["admissions"])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Linear trend extrapolation
            n_window = min(6, len(df))
            if n_window < 2:
                prediction = last_obs_val
            else:
                window = df.iloc[-n_window:].reset_index(drop=True)
                x = np.arange(n_window, dtype=np.float64)
                y = window["admissions"].values.astype(np.float64)
                first_selected_date = window.iloc[0]["date"]

                # Fit linear regression
                slope, intercept = np.polyfit(x, y, 1)

                # Compute target x in weeks from first selected date
                x_target = (target_end_date - first_selected_date).days / 7.0

                prediction = slope * x_target + intercept
                prediction = max(0.0, prediction)
        else:
            # Prior-year analogue with median aggregation over ±14 day window
            cand = target_end_date - pd.Timedelta(days=364)

            # Find all rows within ±14 days of cand
            diff = (df["date"] - cand).abs()
            mask_14 = diff <= pd.Timedelta(days=14)
            candidates = df[mask_14]

            if len(candidates) >= 2:
                prediction = float(candidates["admissions"].median())
            elif len(candidates) == 1:
                prediction = float(candidates.iloc[0]["admissions"])
            else:
                # Fallback 1: median of rows within 28 days of cand
                mask_28 = (df["date"] - cand).abs() <= pd.Timedelta(days=28)
                if mask_28.any():
                    prediction = float(df.loc[mask_28, "admissions"].median())
                else:
                    # Fallback 2: overall median
                    prediction = float(df["admissions"].median())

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
