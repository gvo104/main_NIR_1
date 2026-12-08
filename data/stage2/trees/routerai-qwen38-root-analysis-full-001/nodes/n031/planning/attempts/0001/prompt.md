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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 11319.080996269768, "summary": "During the autumn rise phase, admissions grow approximately exponentially. Fitting a log-linear trend to the most recent 8 observations and projecting 1-2 weeks forward captures the momentum. Expect | Log-Linear Trend Extrapolation for weekly US influenza hospital admissions.\n\nMechanism: Fits OLS log(y) = a + b*t on the last N=min(8, len) observations,\nthen projects h weeks forward where h is com"}, {"node_id": "n006", "status": "PASS", "mae": 9213.828571428572, "summary": "The value from the same Saturday 52 weeks prior captures the dominant seasonal level of flu admissions. For the 7 long-lag origins (161-203 days) where the parent's log-linear extrapolation over 23- | Seasonal Naive (52-week calendar lag) for weekly US influenza hospital admissions.\n\nMechanism: The forecast for target_end_date is the observed admissions value\nat the same calendar date 52 weeks (3"}, {"node_id": "n014", "status": "PASS", "mae": 6235.571428571428, "summary": "For origins where the last observation is within 28 days of target_end_date (28 of 35 origins), persistence captures the current level and momentum far better than a 52-week-prior value. For origins | Lag-aware hybrid: persistence for short-lag, seasonal naive for long-lag.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_obs_date).days\n- If lag_days <= 28: use persistence (last observed "}, {"node_id": "n031", "status": "PASS", "mae": 6157.32602919222, "summary": "Flu seasons vary in peak intensity year over year. The raw 52-week-prior value assumes the current season will match last year's intensity. Scaling the seasonal naive by the ratio of the current sea | Seasonal intensity scaling for long-lag forecasts.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_obs_date).days\n- If lag_days <= 28: use persistence (last observed admissions value).\n- If"}]
```

# Selected parent result

```json
{"mae": 6157.32602919222, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Seasonal intensity scaling for long-lag forecasts.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 28: use persistence (last observed admissions value).
- If lag_days > 28 (long-lag branch):
  1. Find seasonal_naive_value: nearest observation to target_end_date - 364 days
     within ±28 days (with ±14 day priority).
  2. Find current_peak: max admissions among observations strictly after
     (target_end_date - 364 days). This captures the most recent flu season's peak.
  3. Find prior_peak: max admissions among observations in the window
     (target_end_date - 728 days, target_end_date - 364 days]. This captures
     the prior season's peak.
  4. If both peaks found and prior_peak > 0:
       intensity_ratio = current_peak / prior_peak, clipped to [0.5, 2.0]
       prediction = seasonal_naive_value * intensity_ratio
  5. Fallbacks: if either peak is not found or prior_peak == 0, use
     seasonal_naive_value directly.

Deviation from direction: The direction specifies a 180-day window for finding
the current season peak, but the control check expects the peak at 2024-03-23
which is 238 days before target_end_date (2024-11-16). To match the intended
mechanism (capturing the most recent full season peak), I use the window
"all observations after seasonal_date" for the current peak and "all observations
in the prior 364-day window before seasonal_date" for the prior peak. This is
more robust and aligns with the check's expected behavior.

Applicability: For the 7 long-lag origins (161-203 day lag), the seasonal
intensity ratio corrects for year-over-year flu season strength differences.
For short-lag origins, persistence is used unchanged from the parent.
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
        last_obs_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Persistence: use last observed value
            prediction = last_obs_value
        else:
            # Seasonal naive: find observation closest to target_end_date - 364 days
            seasonal_date = target_end_date - pd.Timedelta(days=364)
            date_diff = (df["date"] - seasonal_date).abs()

            # Try ±14 days first
            within_14 = date_diff <= pd.Timedelta(days=14)
            if within_14.any():
                candidates = df[within_14]
                min_diff = (candidates["date"] - seasonal_date).abs().min()
                closest = candidates[
                    (candidates["date"] - seasonal_date).abs() == min_diff
                ]
                seasonal_naive_value = float(closest["admissions"].iloc[0])
            else:
                # Try ±28 days
                within_28 = date_diff <= pd.Timedelta(days=28)
                if within_28.any():
                    candidates = df[within_28]
                    min_diff = (candidates["date"] - seasonal_date).abs().min()
                    closest = candidates[
                        (candidates["date"] - seasonal_date).abs() == min_diff
                    ]
                    seasonal_naive_value = float(closest["admissions"].iloc[0])
                else:
                    # Fallback: mean of observations in same month ± 1 month
                    target_month = target_end_date.month
                    valid_months = set()
                    for dm in [-1, 0, 1]:
                        m = (target_month - 1 + dm) % 12 + 1
                        valid_months.add(m)

                    month_mask = df["date"].dt.month.isin(valid_months)
                    if month_mask.any():
                        seasonal_naive_value = float(
                            df.loc[month_mask, "admissions"].mean()
                        )
                    else:
                        # Overall mean
                        seasonal_naive_value = float(df["admissions"].mean())

            # Now apply intensity scaling
            # Current peak: max admissions among observations after seasonal_date
            current_mask = df["date"] > seasonal_date
            if current_mask.any():
                current_peak = float(df.loc[current_mask, "admissions"].max())
            else:
                current_peak = None

            # Prior peak: max admissions among observations in
            # (seasonal_date - 364, seasonal_date]
            prior_start = seasonal_date - pd.Timedelta(days=364)
            prior_mask = (df["date"] > prior_start) & (df["date"] <= seasonal_date)
            if prior_mask.any():
                prior_peak = float(df.loc[prior_mask, "admissions"].max())
            else:
                prior_peak = None

            # Apply intensity ratio if both peaks are available
            if current_peak is not None and prior_peak is not None and prior_peak > 0:
                intensity_ratio = current_peak / prior_peak
                intensity_ratio = np.clip(intensity_ratio, 0.5, 2.0)
                prediction = seasonal_naive_value * intensity_ratio
            else:
                # Fallback: use seasonal naive directly
                prediction = seasonal_naive_value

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
