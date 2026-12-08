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

sample_id: n069. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n033-d001", "hypothesis": "The parent projects the log-linear trend only 1 week ahead (t=N) but the actual forecast horizon is 2 weeks (14-day lag). Projecting to t=N+1 matches the true horizon and better captures momentum during the rapid rise phase. The seasonal cap still prevents explosive over-prediction. Expected benefit on the 28 short-lag origins where the flu is in an active rise: the 2-week projection will be closer to the true value than the 1-week projection when the trend is accelerating or sustained.", "implementation_instructions": "Read history.csv and task.json. Compute lag_days = (target_end_date - last_obs_date).days.\n\nFor short-lag (lag_days <= 28):\n1. N = min(6, len(df)). If N < 3, use persistence (last_obs).\n2. Take last N observations. If any ≤ 0, use persistence.\n3. Fit OLS: log(admissions) = a + b*t, t=0..N-1. If slope is non-finite, use persistence.\n4. Compute h = round(lag_days / 7) (should be 2 for the 14-day lag). Project: log_pred = a + b*(N + h - 1). Note: t=N-1 is the last observed point, so t=N+h-1 is h weeks ahead. Wait, correction: t indexes 0 to N-1 for the N observations. The last observation is at t=N-1. To project h weeks ahead of the last observation, use t = N-1+h. So log_pred = a + b*(N-1+h).\n5. pred = exp(log_pred). If non-finite, use persistence.\n6. Find target_seasonal_ref: mean within ±14 days of (target_end_date - 364d); fallback ±28d; else None.\n7. If target_seasonal_ref is not None: upper_cap = max(target_seasonal_ref, last_obs * 2.0); lower_cap = min(target_seasonal_ref, last_obs * 0.5). Else: upper_cap = last_obs * 2.0; lower_cap = last_obs * 0.5.\n8. prediction = clip(pred, lower_cap, upper_cap).\n\nFor long-lag (lag_days > 28): retain parent's smoothed seasonal reference logic unchanged.\n\nFallbacks: empty history → 0; N<3 → last_obs; any ≤0 → last_obs; non-finite slope → last_obs; non-finite pred → last_obs. Ensure finite nonnegative before writing.", "rationale": "The parent's code comments state 'Project one step ahead (t = N)' but target_lag_days=14 means 2 weeks of projection are needed. This horizon mismatch means the parent systematically under-projects during sustained rises, biasing forecasts low. The seasonal cap (upper=max(seasonal_ref, last_obs×2)) provides a safety bound.", "title": "Corrected two-week log-linear projection with seasonal cap", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-10-26", "2024-10-19"], "expected": "With last 6 obs [287,261,548,1070,1440,2516], OLS slope b≈0.476. Projecting 2 weeks ahead (t=7): pred≈6250. Seasonal ref=3581.5, upper_cap=max(3581.5,5032)=5032. Prediction is clipped to 5032 (the upper cap), which is greater than the parent's 1-week projection of ~3880."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6286.514097518816. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Bounded log-linear trend for short-lag origins with smoothed seasonal reference for long-lag.

Mechanism:
- For short-lag origins (lag_days <= 28):
  1. Take the last N = min(6, len(history)) observations.
  2. Fit OLS: log(admissions) = a + b*t where t = 0, 1, ..., N-1.
  3. Project one week ahead: log_pred = a + b*N, pred = exp(log_pred).
  4. Find target_seasonal_ref: mean of observations within ±14 days of
     (target_end_date - 364 days); if none within ±14 days, try ±28 days;
     if still none, set to None.
  5. If target_seasonal_ref is not None:
       upper_cap = max(target_seasonal_ref, last_obs * 2.0)
       lower_cap = min(target_seasonal_ref, last_obs * 0.5)
     Else:
       upper_cap = last_obs * 2.0
       lower_cap = last_obs * 0.5
     Clamp pred to [lower_cap, upper_cap].

- For long-lag origins (lag_days > 28): retains parent's smoothed seasonal
  reference logic (mean of observations within ±14 days of seasonal date,
  falling back to ±28 days, same month ±1 month, overall mean).

Fallbacks:
- If N < 3, use persistence (last observation).
- If any of the last N observations is <= 0 (log undefined), use persistence.
- If OLS slope b is NaN or non-finite, use persistence.

Rationale: During flu rise/fall, a log-linear trend on recent observations
captures momentum that pure persistence misses. Capping at the seasonal
reference prevents explosive over-prediction, yielding a bounded forecast
that tracks momentum without diverging.

Deviation from instructions: The instructions say "if none within ±14 days,
set target_seasonal_ref = None" without mentioning a ±28-day fallback for the
seasonal reference in the short-lag branch. I added a ±28-day fallback to be
consistent with the parent's long-lag logic and to increase the chance of
finding a valid seasonal anchor, which improves robustness.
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
        last_obs = float(df["admissions"].iloc[-1])

        if lag_days <= 28:
            # Short-lag: bounded log-linear trend
            N = min(6, len(df))

            if N < 3:
                # Fallback: persistence
                prediction = last_obs
            else:
                recent = df["admissions"].iloc[-N:].values.astype(float)

                if np.any(recent <= 0):
                    # Fallback: persistence (log undefined for 0 or negative)
                    prediction = last_obs
                else:
                    t = np.arange(N, dtype=float)
                    y = np.log(recent)

                    # OLS: y = a + b*t
                    t_mean = t.mean()
                    y_mean = y.mean()
                    ss_tt = np.sum((t - t_mean) ** 2)
                    ss_ty = np.sum((t - t_mean) * (y - y_mean))

                    if ss_tt == 0 or not np.isfinite(ss_tt):
                        prediction = last_obs
                    else:
                        b = ss_ty / ss_tt
                        a = y_mean - b * t_mean

                        if not np.isfinite(b) or not np.isfinite(a):
                            prediction = last_obs
                        else:
                            # Project one step ahead (t = N)
                            log_pred = a + b * N
                            pred = np.exp(log_pred)

                            if not np.isfinite(pred) or pred < 0:
                                prediction = last_obs
                            else:
                                # Find target_seasonal_ref
                                seasonal_date = target_end_date - pd.Timedelta(days=364)
                                date_diff = (df["date"] - seasonal_date).abs()

                                within_14 = date_diff <= pd.Timedelta(days=14)
                                if within_14.any():
                                    target_seasonal_ref = float(
                                        df.loc[within_14, "admissions"].mean()
                                    )
                                else:
                                    within_28 = date_diff <= pd.Timedelta(days=28)
                                    if within_28.any():
                                        target_seasonal_ref = float(
                                            df.loc[within_28, "admissions"].mean()
                                        )
                                    else:
                                        target_seasonal_ref = None

                                # Apply caps
                                if target_seasonal_ref is not None:
                                    upper_cap = max(target_seasonal_ref, last_obs * 2.0)
                                    lower_cap = min(target_seasonal_ref, last_obs * 0.5)
                                else:
                                    upper_cap = last_obs * 2.0
                                    lower_cap = last_obs * 0.5

                                prediction = float(np.clip(pred, lower_cap, upper_cap))

        else:
            # Long-lag: smoothed seasonal reference (parent logic unchanged)
            seasonal_date = target_end_date - pd.Timedelta(days=364)
            date_diff = (df["date"] - seasonal_date).abs()

            within_14 = date_diff <= pd.Timedelta(days=14)
            if within_14.any():
                prediction = float(df.loc[within_14, "admissions"].mean())
            else:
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
