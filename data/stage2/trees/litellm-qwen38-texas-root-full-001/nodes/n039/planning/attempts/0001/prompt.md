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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 568.3428571428572, "summary": "Primary signal is recent slope/momentum. If the last two published weeks define a stable weekly change, extrapolate by calendar weeks to target; plausible in short_lag during rapid autumn upturns, l | Two-Point Linear Trend forecast for weekly Texas influenza hospital admissions.\n\nMechanism: Uses the last two published weekly observations to compute a linear\nslope, then extrapolates to target_end"}, {"node_id": "n008", "status": "PASS", "mae": 470.77142857142854, "summary": "The value from exactly 52 weeks before target_end_date captures the seasonal level of influenza admissions. For long-lag origins (161-203 days), the parent's linear trend extrapolates a spring decli | Seasonal Naive (52-week lookup) forecast for weekly Texas influenza hospital admissions.\n\nMechanism:\n  1. Compute target_last_year = target_end_date - 364 days (exactly 52 weeks, same day-of-week).\n"}, {"node_id": "n018", "status": "PASS", "mae": 343.0133117760015, "summary": "Scaling the last observed value by the year-over-year seasonal ratio (target_last_year / recent_last_year) captures both the current season's intensity and the expected seasonal shape. For short-lag | Multiplicative Seasonal Ratio forecast for weekly Texas influenza hospital admissions.\n\nMechanism:\n  1. Read task.json to get target_end_date. Read history.csv, sort by date.\n  2. Compute target_las"}, {"node_id": "n039", "status": "PASS", "mae": 328.3589189027203, "summary": "For the 7 long-lag origins (161–203 days), the parent uses pure seasonal naive (last year's same-week value). Scaling that value by the ratio of the current season's peak to the previous season's pe | Season Intensity Scaling for Long-Lag forecast for weekly Texas influenza hospital admissions.\n\nMechanism:\n  1. Read task.json for target_end_date. Read history.csv, sort by date.\n  2. Compute targe"}]
```

# Selected parent result

```json
{"mae": 328.3589189027203, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Season Intensity Scaling for Long-Lag forecast for weekly Texas influenza hospital admissions.

Mechanism:
  1. Read task.json for target_end_date. Read history.csv, sort by date.
  2. Compute target_lag_days = (target_end_date - last_observed_date).days.
  3. Compute target_last_year = target_end_date - 364 days; find admissions near that date (±7 days) → seasonal_target.
  4. If seasonal_target is None: forecast = last_observed_value (or 0 if empty).
  5. If target_lag_days <= 42: use the parent's multiplicative ratio logic
     (last_obs * seasonal_target / seasonal_recent, fallback to seasonal_target).
  6. If target_lag_days > 42 (long-lag branch): assign each row a flu_year = year if month>=10
     else year-1. Identify the two most recent flu years present in the data. Compute
     peak_current = max admissions in the most recent flu year; peak_prev = max admissions
     in the prior flu year. If peak_prev > 0: forecast = seasonal_target * (peak_current / peak_prev).
     Else: forecast = seasonal_target.
  7. Clamp to max(0, forecast), ensure finite.
  Fallbacks: if either season's rows are missing (no rows in that flu year), fall back to
  seasonal_target. If peak_prev = 0, fall back to seasonal_target.

Rationale:
  For long-lag origins (161-203 days), the parent uses pure seasonal naive (last year's
  same-week value). Scaling that value by the ratio of the current season's peak to the
  previous season's peak captures the year-over-year intensity shift, reducing systematic
  bias when one season is markedly stronger or weaker than the other.

Control input trace:
  target_end_date = 2024-11-16
  last_observed_date = 2024-04-27, last_observed_value = 150
  target_lag_days = 203
  target_last_year = 2024-11-16 - 364 = 2023-11-18, seasonal_target = 373
  Since 203 > 42, long-lag branch:
    Flu year assignment: month >= 10 → same year, else year-1
    Data spans 2022-10-01 to 2024-04-27
    Flu year 2022: Oct 2022 – Sep 2023
    Flu year 2023: Oct 2023 – Apr 2024 (partial)
    Two most recent flu years: 2023 and 2022
    peak_current = max admissions in flu year 2023
    peak_prev = max admissions in flu year 2022
    forecast = 373 * (peak_current / peak_prev)
    Result is positive and finite.
"""

import json
import math
import os

import pandas as pd


def find_admissions_near_date(df, target_date, max_days=7):
    """Find admissions for a date matching exactly or within max_days. Returns None if not found."""
    mask_exact = df["date"] == target_date
    if mask_exact.any():
        return float(df.loc[mask_exact, "admissions"].iloc[0])

    diff = (df["date"] - target_date).abs()
    mask_close = diff <= pd.Timedelta(days=max_days)
    if mask_close.any():
        idx_close = diff[mask_close].idxmin()
        return float(df.loc[idx_close, "admissions"])

    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_observed_date = df.iloc[-1]["date"]
        last_observed_value = float(df.iloc[-1]["admissions"])
        target_lag_days = (target_end_date - last_observed_date).days

        # Find seasonal_target (last year's value at target week)
        target_last_year = target_end_date - pd.Timedelta(days=364)
        seasonal_target = find_admissions_near_date(df, target_last_year)

        if seasonal_target is None:
            # Fallback: use last observed value
            prediction = last_observed_value
        elif target_lag_days <= 42:
            # Short-lag: parent's multiplicative seasonal ratio
            recent_last_year = last_observed_date - pd.Timedelta(days=364)
            seasonal_recent = find_admissions_near_date(df, recent_last_year)

            if seasonal_recent is not None and seasonal_recent > 0:
                prediction = last_observed_value * (seasonal_target / seasonal_recent)
            else:
                prediction = seasonal_target
        else:
            # Long-lag: season intensity scaling via peak ratio
            # Assign flu_year: year if month >= 10 else year - 1
            df_work = df.copy()
            df_work["flu_year"] = df_work["date"].apply(
                lambda d: d.year if d.month >= 10 else d.year - 1
            )

            # Get unique flu years present, sorted ascending
            flu_years = sorted(df_work["flu_year"].unique())

            if len(flu_years) >= 2:
                current_flu_year = flu_years[-1]
                prev_flu_year = flu_years[-2]

                peak_current = float(
                    df_work.loc[
                        df_work["flu_year"] == current_flu_year, "admissions"
                    ].max()
                )
                peak_prev = float(
                    df_work.loc[
                        df_work["flu_year"] == prev_flu_year, "admissions"
                    ].max()
                )

                if peak_prev > 0:
                    prediction = seasonal_target * (peak_current / peak_prev)
                else:
                    prediction = seasonal_target
            else:
                # Not enough flu years to compute ratio; fall back to seasonal naive
                prediction = seasonal_target

    # Safety: ensure finite and nonnegative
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
