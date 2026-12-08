# Planning contract

Select K independently implementable directions for the supplied parent. Base the selection on the released data, the parent's code and aggregate score, and the ancestor path. A score difference is evidence about overall performance, not about why or on which dates a method failed.

For a successful parent, compare plausible predictive signals and assumptions before selecting the directions. Ask what information the parent discards and which methods could use it at the measured lead times. Prefer alternatives whose core forecast mechanisms differ when supported by the inputs. A change to a window, weight, or switch between the same estimates is a refinement. Retain refinements with a concrete expected benefit. For a failed parent, propose repairs to the failing operation that preserve its interface and intended method.

Use only rows released by the issue date. Resolve dates and horizons on the calendar. For a learned method, state how historical training features match the information and horizon available at forecast time. Provide a fallback for missing prerequisites, including zero denominators whenever relevant.

Each direction must use one supplied fixed input as its check. Use its case ID and list one to three distinct observation dates shown in its recent or calendar rows. These dates must be available to the forecast on that input. State the expected branch or a verifiable result on that case. Use the actual dates and values in the supplied cases. Prefer a branch or invariant when exact forecast arithmetic is cumbersome. Do not invent a separate dated example.

Return only one JSON object with the top-level key "directions" containing exactly K elements. Each element must have exactly the following fields:

```json
{
  "title": "<short name>",
  "hypothesis": "<signal, expected effect and when>",
  "rationale": "<one observation from the supplied context>",
  "implementation_instructions": "<steps, required inputs and fallback>",
  "check": {
    "case_id": "<short_lag or long_lag>",
    "observation_dates": ["<YYYY-MM-DD from that case>"],
    "expected": "<one short statement of branch or expected result>"
  }
}
```

Keep the directions concise. Each text field has a 3000-character limit, except titles (120) and the check expectation (400). Output the final object directly, without a Markdown fence.

K = 2

# Task

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released inputs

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

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 11319.080996269768, "summary": "During the autumn rise phase, admissions grow approximately exponentially. Fitting a log-linear trend to the most recent 8 observations and projecting 1-2 weeks forward captures the momentum. Expect | Log-Linear Trend Extrapolation for weekly US influenza hospital admissions.\n\nMechanism: Fits OLS log(y) = a + b*t on the last N=min(8, len) observations,\nthen projects h weeks forward where h is com"}, {"node_id": "n006", "status": "PASS", "mae": 9213.828571428572, "summary": "The value from the same Saturday 52 weeks prior captures the dominant seasonal level of flu admissions. For the 7 long-lag origins (161-203 days) where the parent's log-linear extrapolation over 23- | Seasonal Naive (52-week calendar lag) for weekly US influenza hospital admissions.\n\nMechanism: The forecast for target_end_date is the observed admissions value\nat the same calendar date 52 weeks (3"}, {"node_id": "n015", "status": "PASS", "mae": 6260.6, "summary": "A single observation at the exact 52-week-prior date is a noisy estimate of the seasonal level. Averaging all observations within ±14 days of the seasonal date reduces variance by pooling 3-4 weekly | Smoothed multi-week seasonal reference for long-lag origins.\n\nMechanism:\n- For short-lag origins (lag_days <= 28): uses persistence (last observation),\n  which is most relevant when the last data po"}, {"node_id": "n033", "status": "PASS", "mae": 6286.514097518816, "summary": "During the flu rise or fall phase, a log-linear trend on recent observations captures momentum that pure persistence misses. Capping the extrapolation at the seasonal reference prevents the explosiv | Bounded log-linear trend for short-lag origins with smoothed seasonal reference for long-lag.\n\nMechanism:\n- For short-lag origins (lag_days <= 28):\n  1. Take the last N = min(6, len(history)) observ"}]
```

# Selected parent result

```json
{"mae": 6286.514097518816, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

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
