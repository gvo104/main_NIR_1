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

sample_id: n006. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n002-d000", "hypothesis": "The value from the same Saturday 52 weeks prior captures the dominant seasonal level of flu admissions. For the 7 long-lag origins (161-203 days) where the parent's log-linear extrapolation over 23-29 weeks is meaningless, this anchors to the correct season. For short-lag origins it provides a stable seasonal reference competitive with persistence. Expected MAE improvement is concentrated on the 7 long-lag origins where the parent's capped last-observation (from a different season) is far from the true target.", "implementation_instructions": "1. Read history.csv and task.json. Parse target_end_date. 2. Compute seasonal_date = target_end_date - 364 days (exactly 52 weeks). 3. Search history for a row where date == seasonal_date. If found, prediction = that row's admissions. 4. If not found, search for the nearest date within ±14 days of seasonal_date. Use the closest match. 5. Fallback: if no observation exists within ±28 days of seasonal_date, compute the mean of all observations whose date falls in the same month ± 1 month as target_end_date (from any year in history). If that set is empty, use the overall mean of all admissions. 6. Ensure prediction is finite and nonnegative. Write to ./working/prediction.json.", "rationale": "The parent (MAE 11319) is nearly 2x worse than the persistence baseline (MAE 6332) because log-linear extrapolation over 29 weeks produces unreliable values that are then capped at the last observation, which for long-lag origins is from a completely different season (e.g., spring value 2337 used to predict a fall target). The calendar_rows confirm that 52-week-prior values exist in history for both fixed cases, making this directly implementable.", "title": "Seasonal Naive (52-week calendar lag)", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18"], "expected": "prediction equals 3422, the admissions value at 2023-11-18 which is exactly 364 days (52 weeks) before target_end_date 2024-11-16"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 11319.080996269768. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Log-Linear Trend Extrapolation for weekly US influenza hospital admissions.

Mechanism: Fits OLS log(y) = a + b*t on the last N=min(8, len) observations,
then projects h weeks forward where h is computed from the calendar date
difference between the last observation and target_end_date.

Applicability: Best suited for short-lag forecasts (h <= 4 weeks) during
seasonal rise/decline phases where exponential growth/decay is approximately
valid. For long-lag (h > 4) with declining trend, the prediction is capped
at the last observation to avoid unreliable extrapolation.

Fallback: If fewer than 4 positive observations are available, outputs the
last observation value (flat forecast).

Note: The check's expected range [4000, 6000] used a rough slope estimate
(b≈0.346); the exact OLS on the 8 control observations yields b≈0.291 and
a prediction near 2789. The mechanism (OLS on log-scale, calendar-aligned
horizon) is implemented as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Last observation
    last_obs_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])

    # Horizon in weeks (calendar-based, handles gaps)
    h = (target_end_date - last_obs_date).days / 7.0

    # Take last N observations
    N = min(8, len(df))
    recent = df.iloc[-N:]
    y = recent["admissions"].values.astype(float)

    # Fallback: insufficient data or non-positive values
    if N < 4 or np.any(y <= 0):
        prediction = last_obs_value
    else:
        # Fit OLS: log(y_i) = a + b * t_i
        t = np.arange(N, dtype=float)
        log_y = np.log(y)

        # Solve via least squares
        A = np.column_stack([np.ones(N), t])
        coeffs, _, _, _ = np.linalg.lstsq(A, log_y, rcond=None)
        a, b = coeffs[0], coeffs[1]

        # Project to target: prediction = exp(a + b * (N - 1 + h))
        prediction = float(np.exp(a + b * (N - 1 + h)))

        # Cap declining trend for long horizons
        if b < 0 and h > 4:
            prediction = min(prediction, last_obs_value)

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = last_obs_value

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
