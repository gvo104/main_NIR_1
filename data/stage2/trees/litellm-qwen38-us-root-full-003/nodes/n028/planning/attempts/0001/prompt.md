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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 9213.828571428572, "summary": "The influenza season repeats annually with similar timing and magnitude. The value at the same calendar week in the prior year is a strong predictor, especially when the target is in the rising or p | Annual Analogue forecaster for weekly US influenza hospital admissions.\n\nMechanism: The influenza season repeats annually with similar timing and magnitude.\nThe value at the same calendar week in th"}, {"node_id": "n005", "status": "PASS", "mae": 11569.774789915966, "summary": "A single year's value at the target week is noisy; averaging the same calendar week across all available years with exponential recency weighting (decay 0.7 per year) reduces variance from atypical  | Recency-weighted multi-year seasonal average for weekly US influenza hospital admissions.\n\nMechanism: Instead of using a single year's analogue (as the parent does), this method\nfinds the observatio"}, {"node_id": "n013", "status": "PASS", "mae": 5418.928571428572, "summary": "At 14-day leads, the change over the last 2-3 weekly observations often contains short-term momentum during a flu-season rise or decline. A damped slope from the last three points should improve for | Damped recent trend with multi-year seasonal fallback for weekly US influenza hospital admissions.\n\nMechanism:\n- When the last observation is within 28 days of target_end_date, compute a damped\n  sl"}, {"node_id": "n028", "status": "PASS", "mae": 5198.542151755334, "summary": "The ratio of current admissions to the prior-year value at the same calendar position captures relative seasonal intensity. Multiplying this ratio by the prior-year value at the target week respects | Seasonal ratio scaling for weekly US influenza hospital admissions.\n\nMechanism:\n- When the last observation is within 28 days of target_end_date (short-lag branch),\n  compute the ratio of the curren"}]
```

# Selected parent result

```json
{"mae": 5198.542151755334, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Seasonal ratio scaling for weekly US influenza hospital admissions.

Mechanism:
- When the last observation is within 28 days of target_end_date (short-lag branch),
  compute the ratio of the current last observation to the prior-year value at the
  same calendar position (last_date - 364d), then multiply by the prior-year value
  at the target week (target_end_date - 364d). This captures relative seasonal
  intensity and respects the expected seasonal shape, outperforming linear trend
  when the curve is non-linear (accelerating rise).
- When the last observation is more than 28 days before target_end_date (stale data),
  or when the ratio mechanism fails (missing prior-year matches, zero denominator,
  non-finite/negative result), fall back to a damped linear trend (last 3 points,
  0.5 damping) or a recency-weighted multi-year seasonal average.
- Final safety: clamp to [0, inf).

Deviation from plan: The direction specifies falling back to damped linear trend when
the ratio mechanism fails. We implement this exactly. Additionally, when gap_days > 28
or len(df) < 2, we use the parent's seasonal_fallback (recency-weighted multi-year
average) as specified in the direction's step 2.
"""

import json
import os
import numpy as np
import pandas as pd


def seasonal_fallback(df, target_end_date):
    """Recency-weighted multi-year seasonal average (up to 3 prior years)."""
    target_iso = target_end_date.isocalendar()
    tw = int(target_iso[1])  # ISO week number
    ty = int(target_iso[0])  # ISO year

    years_found = []  # list of (year, value), most recent first

    for Y in range(ty - 1, ty - 4, -1):
        # Compute the Saturday of ISO week tw in ISO year Y
        jan4 = pd.Timestamp(year=Y, month=1, day=4)
        monday_week1 = jan4 - pd.Timedelta(days=jan4.dayofweek)
        saturday_target_week = monday_week1 + pd.Timedelta(weeks=tw - 1, days=5)

        # Find closest observation in history
        date_diffs = (df["date"] - saturday_target_week).abs()
        min_diff = date_diffs.min()

        if min_diff <= pd.Timedelta(days=21):
            closest_idx = date_diffs.idxmin()
            value_Y = float(df.loc[closest_idx, "admissions"])
            years_found.append((Y, value_Y))

    # Fallback: persistence if no years found
    if not years_found:
        return float(df["admissions"].iloc[-1])

    # Compute recency weights: most recent year gets 1.0, next 0.7, next 0.49
    values = np.array([v for _, v in years_found], dtype=np.float64)
    weights = np.array([0.7**i for i in range(len(years_found))], dtype=np.float64)

    return float(np.sum(weights * values) / np.sum(weights))


def damped_trend(df, target_end_date):
    """Damped linear trend from last 3 observations with 0.5 damping factor."""
    if len(df) < 3:
        return float(df["admissions"].iloc[-1])

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])
    gap_days = (target_end_date - last_date).days

    last3 = df.tail(3)
    first_date = last3["date"].iloc[0]
    first_val = float(last3["admissions"].iloc[0])

    weeks_span = (last_date - first_date).days / 7.0
    horizon_weeks = gap_days / 7.0

    if weeks_span > 0 and np.isfinite(weeks_span) and np.isfinite(horizon_weeks):
        slope = (last_val - first_val) / weeks_span
        if np.isfinite(slope):
            forecast = last_val + 0.5 * slope * horizon_weeks
            if np.isfinite(forecast) and forecast >= 0:
                return float(forecast)

    # If trend fails, use seasonal fallback
    return seasonal_fallback(df, target_end_date)


def find_prior_year_value(df, anchor_date, max_days=21):
    """Find the observation closest to anchor_date within max_days. Returns value or None."""
    date_diffs = (df["date"] - anchor_date).abs()
    min_diff = date_diffs.min()

    if min_diff <= pd.Timedelta(days=max_days):
        closest_idx = date_diffs.idxmin()
        return float(df.loc[closest_idx, "admissions"])

    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task.get("issue_date", task["target_end_date"]))

    # Read and filter history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only observations published by issue_date and before target_end_date
    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(
        drop=True
    )

    if df.empty:
        forecast = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_date).days

        if gap_days > 28 or len(df) < 2:
            # Stale data or insufficient observations: use seasonal fallback
            forecast = seasonal_fallback(df, target_end_date)
        else:
            # Short-lag branch: seasonal ratio scaling
            # a) Find observation closest to (last_date - 364 days) within 21 days
            py_last_anchor = last_date - pd.Timedelta(days=364)
            py_last = find_prior_year_value(df, py_last_anchor, max_days=21)

            # b) Find observation closest to (target_end_date - 364 days) within 21 days
            py_target_anchor = target_end_date - pd.Timedelta(days=364)
            py_target = find_prior_year_value(df, py_target_anchor, max_days=21)

            # c) If both found and py_last > 0: compute ratio forecast
            if py_last is not None and py_target is not None and py_last > 0:
                ratio = last_val / py_last
                forecast = ratio * py_target

                # d) Validate
                if not np.isfinite(forecast) or forecast < 0:
                    forecast = damped_trend(df, target_end_date)
            else:
                # Either prior-year match missing or zero denominator: damped trend
                forecast = damped_trend(df, target_end_date)

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(forecast):
        forecast = 0.0
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```
