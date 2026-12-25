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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 6332.714285714285, "summary": "Most recent observation approximates the target when the horizon is short (14 days). During seasonal onset the series is rising, so this underestimates but provides a valid lower-bound anchor. For l | Naive last-observation model for weekly US influenza hospital admissions.\n\nMechanism: The forecast is simply the most recent observed admissions value\nfrom history.csv. During seasonal onset (short-"}, {"node_id": "n004", "status": "PASS", "mae": 9213.828571428572, "summary": "Influenza admissions are strongly seasonal, and the 52-week-prior target week is a released, date-specific signal that the last-observation parent discards. This should improve MAE especially on lon | Prior-year same-week seasonal anchor for weekly US influenza hospital admissions.\n\nMechanism: Influenza admissions are strongly seasonal. The 52-week-prior target\nweek is a date-specific signal that"}, {"node_id": "n010", "status": "PASS", "mae": 5380.1869387755105, "summary": "When target_end_date is within about three weeks of the latest released observation, recent week-over-week momentum is a stronger current signal than the raw 52-week prior. A damped linear trend to  | Short-lag damped trend with seasonal fallback for weekly US influenza hospital admissions.\n\nMechanism:\n- When target_end_date is within ~3 weeks (<=21 days) of the latest released observation,\n  rec"}, {"node_id": "n022", "status": "PASS", "mae": 6815.815891392564, "summary": "During rapid flu onset, admissions grow multiplicatively (exponentially), so a damped linear trend systematically underpredicts. Replacing the linear extrapolation with a geometric-mean ratio model  | Geometric growth extrapolation for short-lag onset with seasonal fallback.\n\nMechanism:\n- When target_end_date is within ~3 weeks (<=21 days) of the latest released observation:\n  a. Check for geomet"}]
```

# Selected parent result

```json
{"mae": 6815.815891392564, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Geometric growth extrapolation for short-lag onset with seasonal fallback.

Mechanism:
- When target_end_date is within ~3 weeks (<=21 days) of the latest released observation:
  a. Check for geometric (multiplicative) growth in the last m=6 values.
  b. If growth detected (at least 3 of last 4 values strictly increasing, at least 3
     valid ratios, geometric mean of last 3 ratios > 1.1), use a damped geometric
     ratio model: effective = 1 + 0.7*(geo_ratio - 1), prediction = latest * effective^(lag/7).
  c. Otherwise, fall back to the parent's damped linear trend.
- When target_lag_days > 21, use the 52-week seasonal anchor (parent logic unchanged).

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deviation: None; implements the planner direction exactly.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])

    # Keep finite rows with date <= issue_date
    df = df[df["date"] <= issue_date].copy()
    df = df[np.isfinite(df["admissions"])].copy()
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        latest_date = df["date"].max()
        latest_val = float(df.loc[df["date"] == latest_date, "admissions"].iloc[0])
        target_lag_days = (target_end_date - latest_date).days

        if target_lag_days <= 21:
            # Short-lag branch
            m = min(6, max(3, len(df)))
            m = min(m, len(df))  # cap by actual available rows
            recent = df.tail(m).reset_index(drop=True)

            if len(recent) < 2:
                prediction = latest_val
            else:
                y = recent["admissions"].values.astype(float)
                use_geometric = False

                # All recent values must be > 0 for ratios to be valid
                if all(v > 0 for v in y):
                    # Compute week-over-week ratios for consecutive pairs
                    ratios = []
                    for i in range(1, len(y)):
                        if y[i - 1] > 0:
                            ratios.append(y[i] / y[i - 1])

                    # Growth detection: need at least 3 valid ratios
                    if len(ratios) >= 3:
                        # Check: at least 3 of the last 4 values are strictly increasing
                        last4 = y[-4:] if len(y) >= 4 else y
                        increases = sum(
                            1 for i in range(1, len(last4)) if last4[i] > last4[i - 1]
                        )

                        # Geometric mean of the last 3 valid ratios
                        last3_ratios = ratios[-3:]
                        geo_mean = float(np.prod(last3_ratios) ** (1.0 / 3.0))

                        if increases >= 3 and geo_mean > 1.1:
                            use_geometric = True

                if use_geometric:
                    # Geometric growth branch
                    last3_ratios = ratios[-3:]
                    geo_ratio = float(np.prod(last3_ratios) ** (1.0 / 3.0))
                    effective = 1.0 + 0.7 * (geo_ratio - 1.0)
                    prediction = latest_val * (effective ** (target_lag_days / 7.0))
                    if not np.isfinite(prediction) or prediction < 0:
                        prediction = latest_val
                else:
                    # Non-growth branch: damped linear trend (parent logic)
                    x = ((recent["date"] - latest_date).dt.days / 7.0).values
                    x_mean = x.mean()
                    y_mean = y.mean()
                    Sxx = ((x - x_mean) ** 2).sum()
                    Sxy = ((x - x_mean) * (y - y_mean)).sum()

                    if Sxx == 0:
                        prediction = latest_val
                    else:
                        slope = Sxy / Sxx
                        prediction = latest_val + 0.5 * slope * (target_lag_days / 7.0)
                        if not np.isfinite(prediction):
                            prediction = latest_val
        else:
            # Seasonal fallback branch (parent logic)
            anchor_date = target_end_date - timedelta(weeks=52)

            exact = df[df["date"] == anchor_date]
            if not exact.empty:
                prediction = float(exact.iloc[0]["admissions"])
            else:
                day_diff = (df["date"] - anchor_date).dt.days.abs()
                candidates = df[day_diff <= 7]
                if not candidates.empty:
                    best_idx = day_diff[candidates.index].idxmin()
                    prediction = float(df.loc[best_idx, "admissions"])
                else:
                    lower = target_end_date - timedelta(weeks=56)
                    upper = target_end_date - timedelta(weeks=48)
                    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
                    if not window.empty:
                        prediction = float(window["admissions"].median())
                    else:
                        prediction = latest_val

    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
