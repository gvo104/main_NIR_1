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

sample_id: n020. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n009-d000", "hypothesis": "For the 28 origins with a 14-day observation-to-target lag, the latest admission level and the prior-year week-over-week change are more reliable than global Holt-Winters parameters. Forecast = last_obs * (prior_year_target / prior_year_ref), using calendar-matched dates; expected to reduce MAE when both prior-year points exist and the recent level is nonzero.", "implementation_instructions": "Read task.json and history.csv. Keep finite rows with date <= min(issue_date if present else target_end_date, target_end_date); sort by date. If no rows, write 0.0. last_date/last_val = final row; lag_days=(target_end_date-last_date).days. Helper nearest(d): searchsorted on dates, examine neighbors, return value only if abs(closest-d)<=14 days else None. If lag_days <=28: tp=nearest(target_end_date-364 days); rp=nearest(last_date-364 days); if tp is not None and rp is not None and rp>0 and last_val finite: scale=last_val/rp; scale=clip(scale,0.25,4.0); pred=tp*scale; else pred=tp if tp is not None else last_val. If lag_days>28: pred=nearest(target_end_date-364 days) if found else last_val. If pred nonfinite or pred<0, replace with last_val if finite nonnegative else 0.0. Clamp to >=0 and write round(pred,2). Deterministic O(n); zero denominator falls back to seasonal naive or persistence.", "rationale": "Fixed short_lag gives last 2024-11-09=2516, prior-year 2023-11-11=2776, prior-year target 2023-11-25=4387, while the persistence ancestor (MAE 6332) outperformed Holt-Winters (MAE 9213), supporting a date-anchored simple estimator.", "title": "Short-lag seasonal ratio anchor", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Branch lag_days=14<=28; prediction = 2516 * 4387 / 2776, approximately 3976, finite and nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 9213.828571428572. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Holt-Winters Multiplicative Exponential Smoothing for weekly US influenza
hospital admissions forecasting.

Mechanism:
  1. Read history.csv and task.json. Parse dates and admissions.
  2. Compute steps_ahead = ceil((target_end_date - last_obs_date).days / 7), minimum 1.
  3. If n >= 104 (at least 2 full seasonal cycles of 52 weeks), fit
     statsmodels ExponentialSmoothing with trend='add', seasonal='mul',
     seasonal_periods=52, damped_trend=True, initialization_method='estimated'.
     Forecast steps_ahead steps ahead; take the last forecast value.
  4. Fallback (n < 104 or fitting fails): 52-week seasonal naive - use the
     observation closest in time to (target_end_date - 364 days).
  5. If n < 53, use persistence (last observation value).
  6. Clamp prediction to max(0, value). Ensure finite.

Deviation from planner: Added damped_trend=True. The planner specifies additive
trend but does not address the risk of the trend component extrapolating to
extreme values over large horizons (up to ~29 steps for long-lag origins).
Damped trend is a standard stabilization that preserves the trend-capture
hypothesis (recent acceleration is still reflected) while preventing
unrealistic extrapolation. This is a minor, well-motivated addition.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = df["date"].tolist()
    values = df["admissions"].tolist()
    n = len(values)

    # Determine steps ahead
    last_obs_date = dates[-1]
    lag_days = (target_end_date - last_obs_date).days
    steps_ahead = max(1, int(np.ceil(lag_days / 7.0)))

    prediction = None

    # Primary: Holt-Winters with multiplicative seasonality and additive trend
    if n >= 104:
        try:
            model = ExponentialSmoothing(
                np.array(values, dtype=float),
                trend="add",
                seasonal="mul",
                seasonal_periods=52,
                damped_trend=True,
                initialization_method="estimated",
            )
            fit = model.fit(optimized=True, maxiter=200)
            forecast = fit.forecast(steps_ahead)
            prediction = float(forecast[-1])
        except Exception:
            prediction = None

    # Fallback: 52-week seasonal naive or persistence
    if prediction is None or not np.isfinite(prediction) or prediction < 0:
        if n >= 53:
            # Find observation closest to target_end_date - 364 days
            target_52w_ago = target_end_date - pd.Timedelta(days=364)
            obs_dates = pd.DatetimeIndex(dates)
            idx = obs_dates.get_indexer([target_52w_ago], method="nearest")[0]
            if 0 <= idx < n:
                prediction = float(values[idx])
            else:
                prediction = float(values[-1])
        else:
            # Persistence: use last observation
            prediction = float(values[-1])

    # Clamp to non-negative and ensure finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": round(float(prediction), 2)}, f)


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
