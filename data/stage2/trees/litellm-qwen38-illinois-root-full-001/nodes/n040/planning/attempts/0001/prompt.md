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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 275.22857142857146, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 275.22857142857146, "summary": "Level persistence: the most recent observation is the best single-point estimate of the current level. Primary signal is the last observed value itself. Most reliable in short_lag where the last obs | Naive Last Observation forecast for weekly Illinois influenza hospital admissions.\n\nMechanism: The forecast is the admissions value of the last row in history.csv,\nclamped to be nonnegative. This se"}, {"node_id": "n008", "status": "PASS", "mae": 308.4973067854108, "summary": "Flu admissions are strongly annual. Scaling the previous-year target-week value by the current last observation divided by its previous-year counterpart uses the seasonal calendar and recent intensi | 52-week seasonal ratio forecast for weekly Illinois influenza hospital admissions.\n\nMechanism: Uses the value from the same week last year (target_end_date - 364 days)\nas the base seasonal estimate,"}, {"node_id": "n019", "status": "PASS", "mae": 266.54761904761904, "summary": "For the 28 origins with a 14-day gap, the parent discards the recent week-to-week slope. A short linear trend fitted to the last up to three weekly observations and projected to target_end_date can  | Short-lag linear momentum with seasonal fallback for weekly Illinois influenza\nhospital admissions.\n\nMechanism:\n  1. Compute gap_days = (target_end_date - d_last).days where d_last is the last\n     "}, {"node_id": "n040", "status": "PASS", "mae": 236.19878113885898, "summary": "Blending the 3-point linear trend (momentum) with the 52-week seasonal ratio (seasonal shape) at equal weights reduces MAE by combining two complementary signals. Expected to help most when the rece | Seasonal-momentum blend for short-lag weekly Illinois influenza hospital admissions.\n\nMechanism:\n  1. Read task.json and history.csv; filter to dates <= issue_date; sort by date.\n  2. Compute gap_da"}]
```

# Selected parent result

```json
{"mae": 236.19878113885898, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Seasonal-momentum blend for short-lag weekly Illinois influenza hospital admissions.

Mechanism:
  1. Read task.json and history.csv; filter to dates <= issue_date; sort by date.
  2. Compute gap_days = (target_end_date - d_last).days.
  3. If 0 <= gap_days <= 28 (short-lag branch):
     a) Linear trend: select last 3 rows, fit OLS y = a + b*x with x_i = (date_i - d_last).days/7,
        project to x_target = gap_days/7. Call this pred_linear.
     b) Seasonal ratio: find y_target_prior at (target_end_date - 364 days) with 3-day tolerance;
        find y_dlast_prior at (d_last - 364 days) with 3-day tolerance.
        If both found and y_dlast_prior > 0, compute pred_seasonal = y_target_prior * y_last / y_dlast_prior.
     c) If both pred_linear and pred_seasonal are finite and nonnegative, prediction = 0.5 * pred_linear + 0.5 * pred_seasonal.
     d) If seasonal ratio unavailable (missing dates or zero denominator), fall back to pred_linear alone.
     e) If pred_linear is invalid, fall back to pred_seasonal alone.
  4. If gap_days > 28 or short-lag branch fails entirely (long-gap fallback):
     find value at (target_end_date - 364 days) with 3-day tolerance; if found use it, else use y_last, else 0.
  5. Clamp to nonnegative finite. Write to ./working/prediction.json.

Applicability: Best when the last observation is within ~4 weeks of the target
(short-lag origins). Combines current momentum (linear trend) with prior-year
seasonal shape (ratio method) to reduce variance from either signal's weakness.
For stale origins (long gaps), falls back to the prior-year same-week value.

Deviation from parent: The parent uses pure linear momentum for short-lag origins.
This version blends the linear trend with a 52-week seasonal ratio at equal weights,
capturing both current intensity/direction and the prior-year seasonal anchor.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    task_path = "./input/task.json"
    with open(task_path, "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    history_path = "./input/history.csv"
    df = pd.read_csv(history_path, parse_dates=["date"])

    # Handle edge case: empty history
    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Sort by date and filter to observations published by issue_date
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Build date-to-admissions map and list of dates
    date_map = dict(zip(df["date"], df["admissions"]))
    dates = df["date"].tolist()

    # Get last observation
    d_last = df["date"].iloc[-1]
    y_last = float(df["admissions"].iloc[-1])

    # Function to find value at a target date with tolerance
    def find_value(target_date, tol_days=3):
        """Find admissions value at target_date, allowing up to tol_days drift."""
        if target_date in date_map:
            return float(date_map[target_date])
        best_date = None
        best_diff = tol_days + 1
        for d in dates:
            diff = abs((d - target_date).days)
            if diff < best_diff:
                best_diff = diff
                best_date = d
        if best_date is not None and best_diff <= tol_days:
            return float(date_map[best_date])
        return None

    # Compute gap
    gap_days = (target_end_date - d_last).days
    x_target = gap_days / 7.0

    prediction = None

    # Short-lag branch: gap_days <= 28 and gap_days >= 0
    if 0 <= gap_days <= 28:
        pred_linear = None
        pred_seasonal = None

        # a) Linear trend from last 3 rows
        recent = df.tail(3).reset_index(drop=True)
        n = len(recent)

        if n >= 2:
            x = ((recent["date"] - d_last).dt.days / 7.0).values.astype(float)
            y = recent["admissions"].values.astype(float)

            if x.max() - x.min() > 0:
                xbar = x.mean()
                ybar = y.mean()
                Sxx = np.sum((x - xbar) ** 2)

                if Sxx > 0:
                    b = np.sum((x - xbar) * (y - ybar)) / Sxx
                    a = ybar - b * xbar
                    pred = a + b * x_target

                    if np.isfinite(pred) and pred >= 0:
                        pred_linear = pred

        # b) Seasonal ratio using prior-year values
        y_target_prior = find_value(
            target_end_date - pd.Timedelta(days=364), tol_days=3
        )
        y_dlast_prior = find_value(d_last - pd.Timedelta(days=364), tol_days=3)

        if (
            y_target_prior is not None
            and y_dlast_prior is not None
            and y_dlast_prior > 0
        ):
            pred_seasonal = y_target_prior * y_last / y_dlast_prior
            if not np.isfinite(pred_seasonal) or pred_seasonal < 0:
                pred_seasonal = None

        # c, d, e) Blend or fallback
        if pred_linear is not None and pred_seasonal is not None:
            prediction = 0.5 * pred_linear + 0.5 * pred_seasonal
        elif pred_linear is not None:
            prediction = pred_linear
        elif pred_seasonal is not None:
            prediction = pred_seasonal

    # Fallback / long-gap branch
    if prediction is None:
        y_target_prior = find_value(
            target_end_date - pd.Timedelta(days=364), tol_days=3
        )
        if y_target_prior is not None:
            prediction = y_target_prior
        else:
            prediction = y_last

    # Ensure prediction is finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
