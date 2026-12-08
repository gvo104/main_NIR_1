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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 9213.828571428572, "summary": "The value at the same calendar position last year is a strong predictor of the target, because the seasonal cycle repeats with similar amplitude year to year. Expected to be most reliable in the lon | Annual Analogue (52-week offset) forecasting for weekly US influenza hospital admissions.\n\nMechanism: The admissions value at the same calendar position last year\n(target_end_date - 364 days) is use"}, {"node_id": "n005", "status": "PASS", "mae": 6353.980952380951, "summary": "During the flu season ramp-up, weekly admissions follow an accelerating upward trend. Fitting an ordinary least-squares linear trend to the last 4–6 observations and extrapolating to the target date | Short-term linear trend extrapolation for short-lag origins, with annual analogue\nfallback for long-lag origins.\n\nMechanism:\n- For short-lag origins (target_lag_days <= 14 and len(df) >= 4): Fit an "}, {"node_id": "n013", "status": "PASS", "mae": 7125.923809523808, "summary": "The annual analogue alone (MAE 9213.83 in n001) fails because flu season intensity varies substantially year-to-year. Scaling the annual analogue by a season-intensity ratio—computed as the median o | Season-intensity ratio scaling for long-lag origins.\n\nMechanism:\n- For short-lag origins (target_lag_days <= 14 and n_rows >= 4): Use the parent's\n  linear trend extrapolation logic unchanged.\n- For"}, {"node_id": "n029", "status": "PASS", "mae": 7007.5142857142855, "summary": "For a 14-day-ahead forecast, the most recent weekly observation is a more stable predictor than a linear trend fitted to 4-6 noisy points. Persistence should reduce MAE by approximately 20 points on | Persistence for short-lag origins with season-intensity ratio scaling for long-lag origins.\n\nMechanism:\n- For short-lag origins (target_lag_days <= 14 and n_rows >= 4): Use persistence,\n  i.e., pred"}]
```

# Selected parent result

```json
{"mae": 7007.5142857142855, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Persistence for short-lag origins with season-intensity ratio scaling for long-lag origins.

Mechanism:
- For short-lag origins (target_lag_days <= 14 and n_rows >= 4): Use persistence,
  i.e., prediction = last observed admissions value. This replaces the parent's
  linear trend extrapolation which was found to add noise relative to the simple
  last-value forecast at 2-week lead times.
- For long-lag origins (target_lag_days > 14) with sufficient history (n_rows >= 55):
  1. Find the annual analogue A (closest observation to target_end_date - 364 days).
  2. Compute season-intensity ratio: for each of the last 12 observations, find
     the observation closest to (date - 364 days). If found within 4 days and
     value > 0, compute ratio = current / prior. Collect all valid ratios.
  3. If at least 3 valid ratios exist: ratio = clip(median(ratios), 0.5, 3.0).
     Prediction = A * ratio.
  4. If fewer than 3 valid ratios: fall back to A (unscaled annual analogue).
- Fallbacks: n_rows == 0 -> 0.0; n_rows < 4 -> last value;
  4 <= n_rows < 55 with long lag -> median.

Applicability: Persistence is a stable predictor when the target is close to the
last observation (short lag). The linear trend fitted to 4-6 noisy weekly points
was found to degrade performance (n000 MAE 6332.71 vs n005 MAE 6353.98). The
long-lag branch retains the season-intensity ratio scaling to handle inter-seasonal
intensity variation.

Deviation from plan: None. The implementation follows the direction exactly.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 14 and n_rows >= 4:
            # Short-lag: persistence (last observed value)
            prediction = float(df["admissions"].iloc[-1])
        elif n_rows < 4:
            # Fallback: too few rows for any meaningful forecast
            prediction = float(df["admissions"].iloc[-1])
        elif n_rows < 55:
            # Long-lag but insufficient history for annual analogue
            prediction = float(df["admissions"].median())
        else:
            # Long-lag with sufficient history: season-intensity ratio scaling
            # Step 1: Find annual analogue A (closest observation to target - 364 days)
            target_minus_52 = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - target_minus_52).abs()
            idx_a = date_diffs.idxmin()
            A = float(df.loc[idx_a, "admissions"])

            # Step 2: Compute season-intensity ratio from last 12 observations
            n_ratio_window = min(12, n_rows)
            recent = df.tail(n_ratio_window)

            ratios = []
            for _, row in recent.iterrows():
                d = row["date"]
                target_prior = d - pd.Timedelta(days=364)
                # Find closest observation to target_prior
                diffs = (df["date"] - target_prior).abs()
                idx_closest = diffs.idxmin()
                min_diff = diffs.min()
                # Require within 4 days to ensure correct week matching
                if min_diff <= pd.Timedelta(days=4):
                    prior_val = float(df.loc[idx_closest, "admissions"])
                    curr_val = float(row["admissions"])
                    if prior_val > 0:
                        ratios.append(curr_val / prior_val)

            # Step 3: Apply ratio scaling
            if len(ratios) >= 3:
                ratio = float(np.clip(np.median(ratios), 0.5, 3.0))
                prediction = A * ratio
            else:
                # Fewer than 3 valid ratios: fall back to unscaled annual analogue
                prediction = A

    # Ensure finite and nonnegative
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
