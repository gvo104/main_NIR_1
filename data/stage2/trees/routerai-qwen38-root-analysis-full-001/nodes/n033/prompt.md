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

sample_id: n033. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n015-d001", "hypothesis": "During the flu rise or fall phase, a log-linear trend on recent observations captures momentum that pure persistence misses. Capping the extrapolation at the seasonal reference prevents the explosive over-prediction that caused ancestor n002 to fail (MAE 11319), yielding a bounded forecast that tracks momentum without diverging.", "implementation_instructions": "Read history.csv and task.json. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days <= 28: (1) Take the last N = min(6, len(history)) observations. (2) Fit OLS: log(admissions) = a + b*t where t = 0, 1, ..., N-1. (3) Project: log_pred = a + b*N (one week ahead). pred = exp(log_pred). (4) Find target_seasonal_ref: observations within ±14 days of (target_end_date - 364 days); if none within ±28 days, set target_seasonal_ref = None. (5) If target_seasonal_ref is not None: upper_cap = max(target_seasonal_ref, last_obs * 2.0); lower_cap = min(target_seasonal_ref, last_obs * 0.5). Clamp pred to [lower_cap, upper_cap]. (6) If target_seasonal_ref is None: clamp pred to [last_obs * 0.5, last_obs * 2.0]. Fallback: if N < 3, use persistence. If b is NaN or non-finite, use persistence. For long-lag origins (lag_days > 28), retain the parent's smoothed seasonal reference logic unchanged. Ensure final forecast is finite and nonnegative.", "rationale": "The short_lag recent observations (287, 261, 548, 1070, 1440, 2516) show strong exponential growth with a weekly log-slope of approximately 0.35, projecting to roughly 3500 next week. The seasonal reference (4387) provides a natural upper bound, so the bounded forecast stays in the plausible range [2516, 4387] rather than diverging as unbounded log-linear extrapolation does.", "title": "Bounded log-linear trend for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "The log-linear projection from the last 6 points yields a value strictly between 2516 (last obs) and 4387 (seasonal cap), confirming the bounded trend branch produces a momentum-adjusted forecast above persistence but below the seasonal reference."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6260.6. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Smoothed multi-week seasonal reference for long-lag origins.

Mechanism:
- For short-lag origins (lag_days <= 28): uses persistence (last observation),
  which is most relevant when the last data point is from the same season.
- For long-lag origins (lag_days > 28): instead of using a single point at the
  52-week-prior date, averages all observations within ±14 days of the seasonal
  date. This pools 3-4 weekly readings to reduce variance while preserving the
  seasonal level signal.

Rationale: A single observation at the exact 52-week-prior date is a noisy
estimate of the seasonal level. Averaging nearby weeks smooths week-to-week
noise in flu admissions while maintaining the seasonal anchor. This is most
impactful for long-lag origins where the seasonal value is the sole forecast
signal.

Fallback hierarchy for long-lag:
1. Mean of observations within ±14 days of seasonal_date
2. Mean of observations within ±28 days of seasonal_date
3. Mean of observations in same month ± 1 month as target_end_date (any year)
4. Overall mean of all admissions
5. 0 if history is empty

Applicability: Best when the seasonal pattern is stable year-over-year and
week-to-week noise is significant relative to seasonal level changes.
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

    # Handle empty history
    if df.empty:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: persistence (last observation)
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: smoothed seasonal reference
            seasonal_date = target_end_date - pd.Timedelta(days=364)
            date_diff = (df["date"] - seasonal_date).abs()

            # Step 1: Mean within ±14 days
            within_14 = date_diff <= pd.Timedelta(days=14)
            if within_14.any():
                prediction = float(df.loc[within_14, "admissions"].mean())
            else:
                # Step 2: Mean within ±28 days
                within_28 = date_diff <= pd.Timedelta(days=28)
                if within_28.any():
                    prediction = float(df.loc[within_28, "admissions"].mean())
                else:
                    # Step 3: Mean of same month ± 1 month (any year)
                    target_month = target_end_date.month
                    valid_months = set()
                    for dm in [-1, 0, 1]:
                        m = (target_month - 1 + dm) % 12 + 1
                        valid_months.add(m)

                    month_mask = df["date"].dt.month.isin(valid_months)
                    if month_mask.any():
                        prediction = float(df.loc[month_mask, "admissions"].mean())
                    else:
                        # Step 4: Overall mean
                        prediction = float(df["admissions"].mean())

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
