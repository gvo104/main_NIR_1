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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 516.0285714285715, "summary": "Primary signal is the most recent observed level. Expected effect: short 14d forecast continues latest value; plausible for short_lag. Assumption: the last week is close to target week and no sudden | Latest observation persistence for weekly CA influenza hospital admissions.\n\nMechanism:\n- If the gap between the last observed date and target_end_date is <= 28 days,\n  output the last observed admi"}, {"node_id": "n007", "status": "PASS", "mae": 479.8421768707483, "summary": "Weekly influenza admissions during the rising phase exhibit positive momentum; a linear trend fitted to the last 6 weeks extrapolated to the target date captures this acceleration that pure persiste | Linear trend extrapolation blended with persistence for weekly CA influenza\nhospital admissions.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observed_date).days.\n- If lag_days <= 28 (sh"}, {"node_id": "n017", "status": "PASS", "mae": 500.18503401360545, "summary": "Flu season intensity shows partial year-to-year persistence. Scaling the prior-year target-week value by the ratio of the most recent season's peak to the prior season's peak adjusts for inter-seaso | Weekly CA influenza hospital admissions forecasting with seasonal peak ratio\nscaling for long-lag origins.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observed_date).days.\n- If lag_days"}, {"node_id": "n036", "status": "PASS", "mae": 479.8421768707483, "summary": "Peak-to-peak ratio is a noisy single-point estimator of inter-season intensity change. Using the median of all point-wise ratios at matching calendar positions between current and prior seasons prov | Weekly CA influenza hospital admissions forecasting with median point-wise\nseasonal ratio scaling for long-lag origins.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observed_date).days.\n"}]
```

# Selected parent result

```json
{"mae": 479.8421768707483, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Weekly CA influenza hospital admissions forecasting with median point-wise
seasonal ratio scaling for long-lag origins.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short lag):
  * Take the last min(6, n) observations.
  * Fit a linear OLS trend using actual day-offsets.
  * If slope > 0, blend 50/50 with persistence; else use persistence only.
- If lag_days > 28 (long lag):
  * Determine baseline (10th percentile, or 50 if n < 20).
  * Identify current season: contiguous block from the end where values > baseline.
  * Identify prior season: scan backward past off-season values to find the next
    contiguous block where values > baseline.
  * For each date in the current season, find the nearest prior-season observation
    within 7 days of (current_date - 364 days). Compute point-wise ratios.
  * If at least 3 valid ratios: median_ratio = median, clamped to [0.3, 3.0].
  * Find prior-year target-week value (nearest to target_end_date - 364 days within 7 days).
  * If found and median_ratio computed: prediction = prior_year_value * median_ratio.
  * Fallbacks: prior-year value alone, median current season * ratio, or median all values.

Applicability: The peak-to-peak ratio is a noisy single-point estimator of inter-season
intensity change. Using the median of all point-wise ratios at matching calendar positions
between current and prior seasons provides a more robust scaling factor, reducing variance
in the long-lag prediction where peak noise or asymmetric seasonal shapes distort the ratio.

Deviation: The "within 7 days" matching is interpreted as within 7 days of the corresponding
calendar position (date - 364 days) in the prior season, since the two seasons are
approximately one year apart in absolute time. This aligns with the check example where
2024-04-27 matches 2023-04-29 (2 days apart in calendar position).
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

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            # Short lag: linear trend blended with persistence
            window_size = min(6, n)
            window = df.iloc[-window_size:].reset_index(drop=True)
            w_n = len(window)

            if w_n >= 3:
                first_date_in_window = window["date"].iloc[0]
                x = (window["date"] - first_date_in_window).dt.days.astype(float).values
                y = window["admissions"].astype(float).values

                try:
                    coeffs = np.polyfit(x, y, 1)
                    b_slope = coeffs[0]
                    a_intercept = coeffs[1]

                    if not (np.isfinite(b_slope) and np.isfinite(a_intercept)):
                        raise ValueError("Non-finite coefficients")

                    x_target = (target_end_date - first_date_in_window).days
                    trend_pred = a_intercept + b_slope * x_target
                    trend_pred = max(0.0, trend_pred)

                    if b_slope > 0:
                        prediction = 0.5 * trend_pred + 0.5 * last_value
                    else:
                        prediction = last_value
                except Exception:
                    prediction = last_value
            else:
                prediction = last_value
        else:
            # Long lag: median point-wise seasonal ratio scaling
            values = df["admissions"].values.astype(float)
            dates = df["date"].values

            # Determine baseline
            if n < 20:
                baseline = 50.0
            else:
                baseline = float(np.percentile(values, 10))

            # Step 1: Find current season (contiguous block from end where values > baseline)
            current_start = n - 1
            while current_start > 0 and values[current_start] > baseline:
                current_start -= 1
            if current_start == 0 and values[0] > baseline:
                current_block_start = 0
            else:
                current_block_start = current_start + 1

            current_dates = dates[current_block_start:]
            current_values = values[current_block_start:]

            # Step 2: Find prior season
            prior_dates = None
            prior_values = None
            i = current_block_start - 1

            while i >= 0:
                if values[i] <= baseline:
                    i -= 1
                else:
                    # Found the end of the prior season
                    prior_end = i
                    prior_start = i
                    while prior_start > 0 and values[prior_start] > baseline:
                        prior_start -= 1
                    prior_dates = dates[prior_start : prior_end + 1]
                    prior_values = values[prior_start : prior_end + 1]
                    break

            # Step 3: Compute point-wise ratios at matching calendar positions
            ratios = []
            if prior_dates is not None and len(prior_dates) > 0:
                prior_ts = pd.DatetimeIndex(prior_dates)
                for idx in range(len(current_dates)):
                    curr_date = pd.Timestamp(current_dates[idx])
                    curr_val = current_values[idx]
                    # Target date in prior year (364 days = 52 weeks, preserves Saturday)
                    target_prior_date = curr_date - pd.Timedelta(days=364)
                    # Find nearest prior-season observation within 7 days
                    diffs = np.abs((prior_ts - target_prior_date).days)
                    min_diff_idx = int(np.argmin(diffs))
                    min_diff = int(diffs[min_diff_idx])
                    if min_diff <= 7:
                        prior_val = prior_values[min_diff_idx]
                        if prior_val > 0:
                            ratios.append(curr_val / prior_val)

            # Step 4: Compute median ratio
            median_ratio = None
            if len(ratios) >= 3:
                median_ratio = float(np.median(ratios))
                median_ratio = max(0.3, min(3.0, median_ratio))

            # Step 5: Find prior-year target-week value
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - prior_year_target).abs()
            min_diff_pos = int(date_diffs.values.argmin())
            min_diff = date_diffs.iloc[min_diff_pos]

            prior_year_value = None
            if min_diff <= pd.Timedelta(days=7):
                prior_year_value = float(df["admissions"].iloc[min_diff_pos])

            # Step 6: Compute prediction with fallbacks
            if prior_year_value is not None and median_ratio is not None:
                prediction = prior_year_value * median_ratio
            elif prior_year_value is not None:
                # Fewer than 3 valid ratios: use prior-year value without scaling
                prediction = prior_year_value
            elif median_ratio is not None:
                # Prior-year value not found: use median of current season * ratio
                prediction = float(np.median(current_values)) * median_ratio
            else:
                # No prior-year value and no valid ratios
                prediction = float(np.median(values))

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

# Planning diagnostic
{"ancestor_id": "n007", "reason": "repeated_predictions"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
