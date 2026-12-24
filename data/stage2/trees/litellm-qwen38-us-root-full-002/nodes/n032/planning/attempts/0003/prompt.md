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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 9213.828571428572, "summary": "The value on the same calendar Saturday one year before the target approximates the seasonal level. Most useful for long-lag origins where no recent data exists near the target, and provides a seaso | Annual analogue: same Saturday 52 weeks prior.\n\nMechanism: Compute analogue_date = target_end_date - 364 days (exactly 52 weeks,\npreserving day-of-week). Find the row in history.csv whose date equal"}, {"node_id": "n006", "status": "PASS", "mae": 6423.668027210882, "summary": "For short-lag origins (28 of 35), the last observation is only 14 days before the target, so a linear trend extrapolation on the most recent 6 weeks captures the current trajectory far better than a | Recent trend extrapolation with seasonal fallback.\n\nMechanism:\n- Compute lag = (target_end_date - last_observed_date).days.\n- If lag <= 28 (short-lag origin): fit OLS linear regression on the last u"}, {"node_id": "n015", "status": "PASS", "mae": 6423.668027210882, "summary": "For long-lag origins, using the median of all observations within ±21 days of the annual analogue date provides a more robust seasonal level estimate than the single closest point, reducing sensitiv | Recent trend extrapolation with seasonal window median for long-lag.\n\nMechanism:\n- Compute lag = (target_end_date - last_observed_date).days.\n- If lag <= 28 (short-lag origin): fit OLS linear regres"}, {"node_id": "n032", "status": "PASS", "mae": 4946.142151755334, "summary": "For lag<=28 origins, OLS trend uses only the recent 2024 trajectory and discards prior-year seasonal growth. Scaling the last observed week by the previous-year week-over-week change from the last w | Short-lag YoY seasonal scaling with parent long-lag seasonal window median.\n\nMechanism:\n- Compute lag = (target_end_date - last_observed_date).days.\n- If lag <= 28 (short-lag origin):\n    1. Compute"}]
```

# Selected parent result

```json
{"mae": 4946.142151755334, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Short-lag YoY seasonal scaling with parent long-lag seasonal window median.

Mechanism:
- Compute lag = (target_end_date - last_observed_date).days.
- If lag <= 28 (short-lag origin):
    1. Compute target_analogue = target_end_date - 364 days.
    2. Compute last_analogue = last_date - 364 days.
    3. For each analogue date, look up the admissions value:
       a. If one or more rows have the exact date, use their median.
       b. Otherwise, find the nearest row within 14 calendar days
          (ties broken by earliest date).
    4. If either analogue value is missing, nonfinite, or last_val <= 0,
       fall back to OLS trend on the last up-to-6 rows (persistence if < 3 rows).
    5. Otherwise: prediction = last_adm * target_val / last_val.
    6. Clip to 0; replace nonfinite with the OLS/persistence fallback.
- If lag > 28 (long-lag origin): use the parent's seasonal window median
  around the annual analogue date (±21 days, widen to ±35, same-month±1 prev
  year, last-52 median, or 0).

Rationale: For short-lag origins, the OLS trend extrapolates only the recent
trajectory and ignores the seasonal growth pattern from the previous year.
Scaling the last observed week by the previous-year week-over-week change
(from last week's 52-week analogue to target's 52-week analogue) captures
the seasonal acceleration/deceleration that is invisible to a short linear
trend, producing origin-specific predictions that better reflect the
expected seasonal level at the target date.
"""

import json
import os
import numpy as np
import pandas as pd


def lookup_analogue_value(df, target_date):
    """Look up admissions for a given date in df.
    - If one or more rows have the exact date, return their median.
    - Otherwise, find the nearest row within 14 calendar days (ties broken by earliest date).
    - Return None if no suitable row found.
    """
    # Exact match
    exact_mask = df["date"] == target_date
    exact_rows = df[exact_mask]
    if len(exact_rows) > 0:
        val = exact_rows["admissions"].median()
        if np.isfinite(val):
            return float(val)

    # Nearest within 14 days
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=14)
    candidates = df[mask]
    if len(candidates) == 0:
        return None

    # Find minimum absolute difference
    min_diff = (candidates["date"] - target_date).abs().min()
    tied = candidates[(candidates["date"] - target_date).abs() == min_diff]
    # Ties broken by earliest date
    best = tied.loc[tied["date"].idxmin()]
    val = float(best["admissions"])
    if np.isfinite(val):
        return val
    return None


def ols_fallback(df, target_end_date):
    """OLS trend on last up-to-6 rows, or persistence if < 3 rows."""
    n = min(6, len(df))
    if n < 3:
        return float(df.iloc[-1]["admissions"])

    recent = df.tail(n).reset_index(drop=True)
    first_date = recent.iloc[0]["date"]
    x = (recent["date"] - first_date).dt.days.values.astype(float)
    y = recent["admissions"].values.astype(float)

    slope, intercept = np.polyfit(x, y, 1)
    target_x = float((target_end_date - first_date).days)

    prediction = intercept + slope * target_x
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = float(df.iloc[-1]["admissions"])
    return prediction


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Handle empty history
    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    last_observed_date = df.iloc[-1]["date"]
    last_adm = float(df.iloc[-1]["admissions"])
    lag = (target_end_date - last_observed_date).days

    if lag <= 28:
        # Short-lag: YoY seasonal scaling
        target_analogue = target_end_date - pd.Timedelta(days=364)
        last_analogue = last_observed_date - pd.Timedelta(days=364)

        target_val = lookup_analogue_value(df, target_analogue)
        last_val = lookup_analogue_value(df, last_analogue)

        if (
            target_val is None
            or last_val is None
            or not np.isfinite(target_val)
            or not np.isfinite(last_val)
            or last_val <= 0
        ):
            # Fallback to OLS/persistence
            prediction = ols_fallback(df, target_end_date)
        else:
            prediction = last_adm * target_val / last_val
            prediction = max(0.0, prediction)
            if not np.isfinite(prediction):
                prediction = ols_fallback(df, target_end_date)
    else:
        # Long-lag: seasonal window median (parent logic unchanged)
        analogue_date = target_end_date - pd.Timedelta(days=364)

        date_diffs = (df["date"] - analogue_date).abs()
        mask_21 = date_diffs <= pd.Timedelta(days=21)
        candidates_21 = df[mask_21]

        if len(candidates_21) >= 1:
            prediction = float(candidates_21["admissions"].median())
        else:
            mask_35 = date_diffs <= pd.Timedelta(days=35)
            candidates_35 = df[mask_35]

            if len(candidates_35) >= 1:
                prediction = float(candidates_35["admissions"].median())
            else:
                target_month = target_end_date.month
                prev_year = target_end_date.year - 1
                months_in_range = set()
                for offset in [-1, 0, 1]:
                    m = (target_month + offset - 1) % 12 + 1
                    months_in_range.add(m)

                mask3 = (df["date"].dt.month.isin(months_in_range)) & (
                    df["date"].dt.year == prev_year
                )
                candidates3 = df[mask3]

                if len(candidates3) > 0:
                    prediction = float(candidates3["admissions"].median())
                else:
                    last52 = df.tail(52)
                    prediction = float(last52["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = float(df.iloc[-1]["admissions"])

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"message": "planner must return exactly 2 directions", "reason": "response_format"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
