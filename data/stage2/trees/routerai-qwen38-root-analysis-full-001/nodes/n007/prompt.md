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

sample_id: n007. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n002-d001", "hypothesis": "The ratio of recent admissions to their own 52-week-prior seasonal reference captures whether the current flu season is running stronger or weaker than last year. Multiplying the target's seasonal reference by this ratio (capped at [0.5, 2.0]) adjusts for inter-annual variation. For short-lag origins where the recent period is in the same season, this refines the pure seasonal naive. For long-lag origins where the recent period is in a different season, the ratio is unreliable, so fall back to pure seasonal naive. Expected benefit: captures the signal that the 2024-25 season is tracking ~91% of the 2023-24 season at the same point in the season.", "implementation_instructions": "1. Read inputs, parse target_end_date. 2. Compute seasonal_target_date = target_end_date - 364 days. Find its value in history (search ±14 days if exact date missing). Call it S_target. 3. Get last_obs_date and last_obs_value from history. 4. Compute h = (target_end_date - last_obs_date).days / 7.0. 5. If h <= 4 (short-lag): compute seasonal_recent_date = last_obs_date - 364 days. Find its value in history (±14 days). Call it S_recent. If S_recent > 0: ratio = last_obs_value / S_recent; clamp ratio to [0.5, 2.0]; prediction = S_target * ratio. If S_recent is 0 or not found: prediction = S_target. 6. If h > 4 (long-lag): prediction = S_target (pure seasonal naive, since the recent period is in a different season and the ratio is uninformative). 7. Fallback: if S_target cannot be found (no observation within ±28 days of seasonal_target_date), use the mean of all observations in the same month ± 1 month as target_end_date. If that is empty, use overall mean. 8. Ensure finite and nonnegative. Write to ./working/prediction.json.", "rationale": "In the short_lag case, the last observation (2516 on 2024-11-09) is 91% of its 52-week-prior reference (2776 on 2023-11-11), suggesting the current season is slightly weaker than last year at this point. The target's seasonal reference (4387 on 2023-11-25) adjusted by this ratio gives ~3975, a more nuanced prediction than either pure seasonal (4387) or persistence (2516). The parent's log-linear fit would extrapolate the rapid recent rise and overshoot significantly.", "title": "Seasonal Ratio with Recency Adjustment", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2023-11-11"], "expected": "prediction is approximately 4387 * (2516/2776) ≈ 3975, within the range [3500, 4500]; the branch taken is short-lag ratio adjustment (h=2 ≤ 4)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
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
