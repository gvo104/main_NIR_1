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
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 839.6479389901948, "summary": "A parametric model with annual and semi-annual sinusoidal components plus linear trend captures the seasonal shape and predicts well at any target date, even when recent data is stale. | Harmonic Regression with Annual Sinusoidal Cycle for weekly California influenza\nhospital admissions forecasting.\n\nModel: y = b0 + b1*t + b2*sin(2*pi*t/52) + b3*cos(2*pi*t/52)\n              + b4*sin"}, {"node_id": "n008", "status": "PASS", "mae": 516.0285714285715, "summary": "The harmonic model's linear trend extrapolation is the primary source of error, especially for the 7 long-lag origins (161-203 days). For the 28 short-lag origins (14 days), the last observation is  | Lag-adaptive forecasting for weekly California influenza hospital admissions.\n\nMechanism:\n- Compute target_lag_days = (target_end_date - last_observed_date).days\n- If target_lag_days <= 28: forecast"}, {"node_id": "n019", "status": "PASS", "mae": 558.4777777777778, "summary": "Using all available years' observations near the target date (within ±14 days of target_end_date minus 364k days) and averaging them reduces variance from single-year anomalies. Expected to reduce M | Multi-year seasonal average for long-lag forecasting of weekly California\ninfluenza hospital admissions.\n\nMechanism:\n- Compute target_lag_days = (target_end_date - last_observed_date).days\n- If targ"}, {"node_id": "n040", "status": "PASS", "mae": 558.4777777777778, "summary": "The harmonic model (annual sinusoidal fit) captures the seasonal shape and can extrapolate to any target date. For long-lag origins (161-203 days stale), the fitted seasonal cycle should predict Nov | Harmonic regression for long-lag origins of weekly California influenza\nhospital admissions.\n\nMechanism:\n- Compute target_lag_days = (target_end_date - last_observed_date).days\n- If target_lag_days "}]
```

# Selected parent result

```json
{"mae": 558.4777777777778, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Harmonic regression for long-lag origins of weekly California influenza
hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observed_date).days
- If target_lag_days <= 28: forecast = last observed admissions (persistence).
- If target_lag_days > 28:
  - If n >= 104 (at least 2 full years of weekly data): Fit harmonic regression
    y = b0 + b1*t + b2*sin(2*pi*t/52) + b3*cos(2*pi*t/52)
    where t = (date - first_date).days / 7 (week index from first observation).
    Use numpy lstsq on design matrix [1, t, sin, cos].
    Prediction = b0 + b1*target_t + b2*sin(2*pi*target_t/52) + b3*cos(2*pi*target_t/52).
  - If n < 104 or lstsq fails: Fall back to multi-year seasonal average
    (anchor at target_end_date - 364*k, collect within ±14 days, mean).
- Clip to nonnegative, ensure finite.

Rationale: The harmonic model uses all historical data to fit a smooth
seasonal curve, which is more robust than a narrow ±14-day window that
may capture atypical weeks. For long-lag origins where the last observation
is 4-5 months stale, the fitted seasonal cycle extrapolates to the target
date using the parametric annual pattern, reducing sensitivity to single-year
anomalies in the lookup window.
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

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    last_observed_date = dates[-1]
    target_lag_days = (target_end_date - last_observed_date).days

    if target_lag_days <= 28:
        # Short lag: persistence (last observed value)
        prediction = float(y[-1])
    else:
        # Long lag: try harmonic regression first, fall back to seasonal average
        prediction = None

        if n >= 104:
            try:
                first_date = dates[0]
                t = (dates - first_date).days / 7.0
                target_t = (target_end_date - first_date).days / 7.0

                # Design matrix: [1, t, sin(2*pi*t/52), cos(2*pi*t/52)]
                sin_term = np.sin(2.0 * np.pi * t / 52.0)
                cos_term = np.cos(2.0 * np.pi * t / 52.0)

                A = np.column_stack([np.ones(n), t, sin_term, cos_term])
                coeffs, residuals, rank, sv = np.linalg.lstsq(A, y, rcond=None)

                # Verify full rank for a well-determined solution
                if rank < 4:
                    raise ValueError(f"Design matrix rank deficient: {rank}")

                target_sin = np.sin(2.0 * np.pi * target_t / 52.0)
                target_cos = np.cos(2.0 * np.pi * target_t / 52.0)

                prediction = float(
                    coeffs[0]
                    + coeffs[1] * target_t
                    + coeffs[2] * target_sin
                    + coeffs[3] * target_cos
                )

                if not np.isfinite(prediction):
                    prediction = None
            except Exception:
                prediction = None

        # Fallback: multi-year seasonal average
        if prediction is None:
            collected_values = []
            first_date = dates[0]

            for k in range(1, 10):
                anchor_date = target_end_date - pd.Timedelta(days=364 * k)

                # Stop if even the latest possible matching date is before
                # the first observation
                if anchor_date + pd.Timedelta(days=14) < first_date:
                    break

                date_diffs = np.abs((dates - anchor_date).days).values
                mask = date_diffs <= 14
                if mask.any():
                    collected_values.extend(y[mask].tolist())

            if collected_values:
                prediction = float(np.mean(collected_values))
            else:
                prediction = float(np.mean(y))

    # Clip to nonnegative
    prediction = max(0.0, prediction)

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = float(np.mean(y))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"ancestor_id": "n019", "reason": "repeated_predictions"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
