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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 9213.828571428572, "summary": "The value at the same calendar position last year is a strong predictor of the target, because the seasonal cycle repeats with similar amplitude year to year. Expected to be most reliable in the lon | Annual Analogue (52-week offset) forecasting for weekly US influenza hospital admissions.\n\nMechanism: The admissions value at the same calendar position last year\n(target_end_date - 364 days) is use"}, {"node_id": "n004", "status": "PASS", "mae": 6235.571428571428, "summary": "When target_lag_days ≤ 14 (28 of 35 origins), the most recent observation is a stronger predictor than the annual analogue because only 2 weeks separate them and the seasonal state has not shifted.  | Regime-switch forecasting for weekly US influenza hospital admissions.\n\nMechanism:\n- Short-lag regime (target_lag_days <= 14): Use persistence (last observed value).\n  Rationale: When the target is "}, {"node_id": "n010", "status": "PASS", "mae": 6619.21142857143, "summary": "During seasonal transitions (ramp-up or decline), pure persistence is biased because it ignores the recent slope. A linear extrapolation of the last 4 observations to target_end_date captures moment | Trend-extrapolated short-lag forecast for weekly US influenza hospital admissions.\n\nMechanism:\n- Short-lag regime (target_lag_days <= 14): Fit a linear regression on the last\n  4 observations (or al"}, {"node_id": "n023", "status": "PASS", "mae": 6237.831428571429, "summary": "A single annual analogue point is sensitive to one noisy week. Averaging the 3 closest observations to target_end_date - 364 days with inverse-distance weights reduces variance while preserving the  | Weighted multi-point annual analogue for long-lag forecasting of weekly US influenza hospital admissions.\n\nMechanism:\n- Short-lag regime (target_lag_days <= 14): Persistence - use the last observed "}]
```

# Selected parent result

```json
{"mae": 6237.831428571429, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Weighted multi-point annual analogue for long-lag forecasting of weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target_lag_days <= 14): Persistence - use the last observed value.
  Rationale: When the target is close to the last observation, the most recent value
  is the best predictor.

- Long-lag regime (target_lag_days > 14): Weighted multi-point annual analogue.
  Compute anchor = target_end_date - 364 days. Find all rows in history within 21 days
  of anchor. If more than 3 exist, take the 3 closest. Compute inverse-distance weights
  w_i = 1.0 / (1.0 + |date_diff_i|.days), normalize to sum to 1, and predict the
  weighted average of their admissions.

  Rationale: A single annual analogue point is sensitive to one noisy week. Averaging
  the 3 closest observations to the anchor with inverse-distance weights reduces
  variance while preserving the seasonal signal. Expected small MAE reduction on the
  long-lag origins where a single off-week could shift the forecast by hundreds of
  admissions.

Fallbacks:
- 0 rows: predict 0.0
- 1 row: predict that value
- No rows within 21 days of anchor: median of all observations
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
    elif n_rows == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_observed_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_observed_date).days

        if target_lag_days <= 14:
            # Short-lag: persistence
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: weighted multi-point annual analogue
            anchor = target_end_date - pd.Timedelta(days=364)

            # Find all rows within 21 days of anchor
            date_diffs = (df["date"] - anchor).abs()
            mask = date_diffs <= pd.Timedelta(days=21)
            candidates = df[mask].copy()
            candidates["abs_diff_days"] = date_diffs[mask].dt.days

            if len(candidates) == 0:
                # Fallback: median of all observations
                prediction = float(df["admissions"].median())
            else:
                # Take up to 3 closest
                if len(candidates) > 3:
                    candidates = candidates.nsmallest(3, "abs_diff_days")

                # Compute inverse-distance weights
                weights = 1.0 / (1.0 + candidates["abs_diff_days"].values.astype(float))
                weights = weights / weights.sum()

                # Weighted average
                prediction = float(
                    np.dot(weights, candidates["admissions"].values.astype(float))
                )

    # Ensure finite and nonnegative
    prediction = float(prediction)
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"message": "duplicate JSON key", "reason": "response_format"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
