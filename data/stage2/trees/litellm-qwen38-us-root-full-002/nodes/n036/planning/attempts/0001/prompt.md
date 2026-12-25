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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 9213.828571428572, "summary": "The value on the same calendar Saturday one year before the target approximates the seasonal level. Most useful for long-lag origins where no recent data exists near the target, and provides a seaso | Annual analogue: same Saturday 52 weeks prior.\n\nMechanism: Compute analogue_date = target_end_date - 364 days (exactly 52 weeks,\npreserving day-of-week). Find the row in history.csv whose date equal"}, {"node_id": "n007", "status": "PASS", "mae": 4946.142151755334, "summary": "The annual analogue captures seasonal timing but assumes the current season has the same amplitude as last year. Scaling the analogue by the ratio of this year's value to last year's value at a comp | Seasonal ratio (YoY amplitude scaling): Annual analogue scaled by recent YoY ratio.\n\nMechanism:\n1. Compute analogue_date = target_end_date - 364 days (52 weeks, same day-of-week).\n   Find the analog"}, {"node_id": "n017", "status": "PASS", "mae": 5176.006437469619, "summary": "For the 7 origins with lag 161-203, there is no recent target-season data and a single 52-week analogue can be noisy; weighting the same calendar-week value across the prior 2-3 years, with the near | Long-lag multi-year seasonal anchor: Weighted combination of prior-year seasonal values.\n\nMechanism:\n1. Compute lag_days = (target_end_date - last_observed_date).days\n2. If lag_days <= 28 (short-lag"}, {"node_id": "n036", "status": "PASS", "mae": 5552.4867062107805, "summary": "The multi-year weighted anchor (weights 0.6^(k-1)) pulls predictions toward earlier-year values, introducing downward bias for long-lag origins. The YoY seasonal ratio captures the current season's  | Seasonal ratio for all origins (no long-lag branch).\n\nMechanism:\n1. Compute analogue_date = target_end_date - 364 days.\n   Find analogue_value via fallback chain:\n     a) Exact date match\n     b) Cl"}]
```

# Selected parent result

```json
{"mae": 5552.4867062107805, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Seasonal ratio for all origins (no long-lag branch).

Mechanism:
1. Compute analogue_date = target_end_date - 364 days.
   Find analogue_value via fallback chain:
     a) Exact date match
     b) Closest date within ±7 days
     c) Median of rows in same calendar month ±1 month of previous year
     d) Median of last 52 rows
2. Compute prior_year_date = last_observed_date - 364 days.
   Find prior_year_value via exact match or ±7 days.
3. If prior_year_value is found and > 0:
     prediction = analogue_value * (last_obs_value / prior_year_value)
   Otherwise:
     prediction = analogue_value
4. Clamp to [0, inf), ensure finite.

Rationale: The parent's multi-year weighted anchor (weights 0.6^(k-1)) for
long-lag origins introduced downward bias by pulling toward earlier-year values.
The YoY seasonal ratio captures the current season's amplitude relative to last
year and is the dominant signal even when the last observation is months before
the target. Removing the long-lag branch and applying the seasonal ratio
uniformly across all 35 origins is expected to reduce MAE.

Check trace (control input):
  target_end_date = 2024-11-16
  last_observed_date = 2024-04-27, last_obs_value = 2337
  analogue_date = 2024-11-16 - 364d = 2023-11-18 → value = 3422
  prior_year_date = 2024-04-27 - 364d = 2023-04-29 → value = 909
  prediction = 3422 * (2337 / 909) ≈ 8798.3
"""

import json
import os
import math
import pandas as pd


def find_value_near_date(df, target_date, tolerance_days=7):
    """Find value at target_date using exact match or within ±tolerance_days."""
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=tolerance_days)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        return float(df.loc[closest_idx, "admissions"])
    return None


def find_analogue_value(df, target_end_date):
    """Find the annual analogue value with full fallback chain."""
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Fallback 1: Exact match
    exact = df[df["date"] == analogue_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # Fallback 2: Closest date within ±7 days
    date_diffs = (df["date"] - analogue_date).abs()
    mask = date_diffs <= pd.Timedelta(days=7)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        return float(df.loc[closest_idx, "admissions"])

    # Fallback 3: Median of rows in same calendar month ±1 month of previous year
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
        return float(candidates3["admissions"].median())

    # Fallback 4: Median of last 52 rows
    last52 = df.tail(52)
    return float(last52["admissions"].median())


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Get last observation
    last_observed_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])

    # Step 1: Find analogue value (target_end_date - 364 days)
    analogue_value = find_analogue_value(df, target_end_date)

    # Step 2: Find prior-year counterpart of last observation
    prior_year_date = last_observed_date - pd.Timedelta(days=364)
    prior_year_value = find_value_near_date(df, prior_year_date, tolerance_days=7)

    # Step 3: Apply seasonal ratio if possible
    if prior_year_value is not None and prior_year_value > 0:
        ratio = last_obs_value / prior_year_value
        prediction = analogue_value * ratio
    else:
        prediction = analogue_value

    # Step 4: Clamp to [0, inf), ensure finite
    prediction = float(prediction)
    if not math.isfinite(prediction):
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
{"path": [{"mae": 4946.142151755334, "node_id": "n007"}, {"mae": 5176.006437469619, "node_id": "n017"}, {"mae": 5552.4867062107805, "node_id": "n036"}], "reason": "mae_stagnation"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
