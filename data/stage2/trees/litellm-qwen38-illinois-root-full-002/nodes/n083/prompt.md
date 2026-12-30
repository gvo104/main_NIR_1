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

sample_id: n083. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n040-d001", "hypothesis": "Blending the recent trend extrapolation with the annual analogue (observations near target_end_date - 365) provides both momentum and a seasonal-level anchor. This reduces error at the start of flu season where pure trend may under-predict the eventual peak level, and at the end where pure trend may over-shoot the decline.", "implementation_instructions": "For lag_days <= 30: (1) Compute trend_component: OLS extrapolation on last min(6, n) observations to target_end_date, floored at 0. Fallback if n < 2: use last observation. (2) Compute analogue_component: find all observations within ±14 days of (target_end_date - 365); prediction = their mean. Fallback if none in window: nearest observation to that date. If no observations at all in history: 0. (3) If analogue_component is available (at least one observation in window or nearest found): prediction = 0.5 * trend_component + 0.5 * analogue_component. Otherwise: prediction = trend_component. (4) Floor at 0. For lag_days > 30: keep the parent's windowed annual analogue logic unchanged. Required inputs: history.csv, task.json.", "rationale": "In the short_lag fixed input, the annual analogue date 2023-11-25 (admissions=102) is only 2 days from target_end_date 2024-11-23, providing a strong seasonal anchor. The parent discards this signal entirely for short-lag origins, using only the last value (34).", "title": "Trend and annual-analogue blend for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25"], "expected": "Prediction is strictly greater than 34 (last observation) and strictly less than 102 (annual analogue value), since it is a 50/50 blend of a trend estimate (~55) and the analogue (102), yielding approximately 78."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 264.65. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Windowed annual analogue for long-lag, persistence for short-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 30: use persistence (last observation value) since recent momentum
  is the best signal when we're close to the target date.
- If lag_days > 30: use a windowed annual analogue:
  (a) Compute analogue_target = target_end_date - 365 days.
  (b) Find all observations within ±14 days of analogue_target.
  (c) If at least one observation exists in the window, prediction = mean of those values.
  (d) If no observations in the window, fall back to the single nearest observation
      to analogue_target.
  (e) If history is empty: prediction = 0.

Rationale: A single annual analogue point is noisy and may fall on a rising or falling
edge of the seasonal curve. Averaging all observations within ±14 days of (target_end_date - 365)
reduces variance and better represents the true seasonal level at that time of year,
especially when the season is in transition.

Repair note: The parent used (series.index - analogue_target).abs() which raises
AttributeError because TimedeltaIndex lacks .abs() in the sandbox pandas version.
Fixed by converting to numpy datetime64 arrays before subtraction and using np.abs(),
which operates element-wise on timedelta64 arrays.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Load task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Load history
    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    series = df.set_index("date")["admissions"].astype(float)

    # Fallback: empty series
    if len(series) == 0:
        prediction = 0.0
    else:
        last_obs_date = series.index[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 30:
            # Short-lag: persistence (last observation captures recent momentum)
            prediction = float(series.iloc[-1])
        else:
            # Long-lag: windowed annual analogue
            analogue_target = target_end_date - pd.Timedelta(days=365)

            # Convert to numpy datetime64 for robust abs comparison
            idx_np = series.index.to_numpy()
            at_np = np.datetime64(analogue_target)
            window_mask = np.abs(idx_np - at_np) <= np.timedelta64(14, "D")
            window_values = series[window_mask]

            if len(window_values) >= 1:
                # Mean of all observations in the window
                prediction = float(window_values.mean())
            else:
                # Fallback: single nearest observation to analogue_target
                idx = series.index.get_indexer([analogue_target], method="nearest")[0]
                if idx >= 0:
                    prediction = float(series.iloc[idx])
                else:
                    prediction = 0.0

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
