```python
"""
Corrected two-week log-linear projection with seasonal cap.

Mechanism:
- For short-lag origins (lag_days <= 28):
  1. Take the last N = min(6, len(history)) observations.
  2. Fit OLS: log(admissions) = a + b*t where t = 0, 1, ..., N-1.
  3. Compute h = round(lag_days / 7) to determine the forecast horizon in weeks.
  4. Project h weeks ahead of the last observation: log_pred = a + b*(N-1+h).
     The last observation is at t=N-1, so t=N-1+h is h weeks beyond it.
  5. Find target_seasonal_ref: mean of observations within ±14 days of
     (target_end_date - 364 days); if none within ±14 days, try ±28 days;
     if still none, set to None.
  6. If target_seasonal_ref is not None:
       upper_cap = max(target_seasonal_ref, last_obs * 2.0)
       lower_cap = min(target_seasonal_ref, last_obs * 0.5)
     Else:
       upper_cap = last_obs * 2.0
       lower_cap = last_obs * 0.5
     Clamp pred to [lower_cap, upper_cap].

- For long-lag origins (lag_days > 28): retains parent's smoothed seasonal
  reference logic (mean of observations within ±14 days of seasonal date,
  falling back to ±28 days, same month ± 1 month, overall mean).

Fallbacks:
- If N < 3, use persistence (last observation).
- If any of the last N observations is <= 0 (log undefined), use persistence.
- If OLS slope b is NaN or non-finite, use persistence.
- If pred is non-finite, use persistence.

Rationale: The parent projected only 1 week ahead (t=N) but the actual
forecast horizon for many origins is 2 weeks (14-day lag). Projecting to
t=N-1+h where h=round(lag_days/7) matches the true horizon and better
captures momentum during rapid rise phases. The seasonal cap still prevents
explosive over-prediction.

Deviation from instructions: The instructions initially suggested t=N+h-1
then corrected to t=N-1+h. We implement the corrected version (t=N-1+h),
which is equivalent to N+h-1 when N>=1. Both forms agree: N-1+h = N+h-1.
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
            # Short-lag: bounded log-linear trend with correct horizon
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
                            # Compute horizon in weeks
                            h = max(1, round(lag_days / 7.0))
                            # Project h weeks ahead of last observation at t=N-1
                            t_proj = N - 1 + h
                            log_pred = a + b * t_proj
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