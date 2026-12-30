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
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 538.3956462585035, "summary": "In short_lag, admissions may have momentum; a least-squares trend over the last 6 weeks extrapolated to target_end captures acceleration or decay. | Recent 6-week linear trend forecast for weekly Texas influenza hospital admissions.\n\nMechanism: Fit a least-squares linear trend (y = a + b*t) to the last 6 weekly\nobservations, then extrapolate to "}, {"node_id": "n006", "status": "PASS", "mae": 470.77142857142854, "summary": "For short-lag origins (target 14 days ahead), the prior-year same-week value captures the seasonal level more reliably than a 6-week linear trend extrapolation. Influenza peaks are driven by recurri | Seasonal naive forecast (prior-year same-week) for weekly Texas influenza hospital admissions.\n\nMechanism: Compute the prior-year target date (target_end_date - 365 days).\nFind the observation in hi"}, {"node_id": "n014", "status": "PASS", "mae": 428.88331586239445, "summary": "Scaling the prior-year target value by the ratio of recent weeks' mean to their prior-year equivalents captures season-to-season level shifts. When the current season is running above or below last  | Smoothed seasonal ratio forecast for weekly Texas influenza hospital admissions.\n\nMechanism:\n1. Compute the prior-year target date (target_end_date - 365 days) and find the\n   closest observation wi"}, {"node_id": "n030", "status": "PASS", "mae": 375.78105444528353, "summary": "For the 28 origins with a 14-day lag, the parent's mean ratio of the last four weeks to their prior-year equivalents can be distorted by isolated high or zero weeks. A clipped median ratio, shrunk t | Robust short-lag seasonal ratio forecast for weekly Texas influenza hospital admissions.\n\nMechanism:\n1. Compute S (seasonal anchor): the observation closest to (target_end_date - 365 days)\n   within"}]
```

# Selected parent result

```json
{"mae": 375.78105444528353, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Robust short-lag seasonal ratio forecast for weekly Texas influenza hospital admissions.

Mechanism:
1. Compute S (seasonal anchor): the observation closest to (target_end_date - 365 days)
   within 14 days, tie-breaking to the earlier date. If none found, S = median of
   the last min(12, n) observations.
2. If the gap between the last observation and target_end_date is <= 42 days
   (short-lag case), compute a robust ratio R from the last min(4, n) observations
   and their prior-year equivalents:
   - For each recent observation (d, v), find the closest observation to (d - 365 days)
     within 14 days. If found with prior value p > 0, compute r = v/p.
   - If at least 2 valid ratios exist: r0 = median(r), R = 1 + 0.6*(r0 - 1),
     clip R to [0.25, 4]. Prediction = S * R.
   - Otherwise, prediction = S.
3. If the gap is > 42 days (long-lag case), prediction = S (seasonal naive).

Deviation from parent: Instead of using the mean ratio (mean_current / mean_prior),
this uses the median of individual ratios shrunk toward 1 with a shrinkage factor
of 0.6 and clipped to [0.25, 4]. This is more robust to isolated high or zero weeks
that can distort the mean ratio, reducing short-lag MAE when weekly admissions are noisy.
"""

import json
import math
import os

import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to observations available by issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Step 1: Compute S (seasonal anchor)
        prior_year_target = target_end_date - pd.Timedelta(days=365)

        date_diffs = (df["date"] - prior_year_target).abs()
        min_diff = date_diffs.min()
        min_diff_days = int(min_diff.days)

        if min_diff_days <= 14:
            # Find all observations at minimum distance, tie-break to earlier date
            candidates = df[date_diffs == min_diff]
            S = float(candidates.sort_values("date").iloc[0]["admissions"])
        else:
            # Fallback: median of last min(12, n) observations
            k = min(12, n)
            S = float(df["admissions"].iloc[-k:].median())

        # Step 2: Compute lag_days
        last_obs_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_obs_date).days

        # Step 3: If lag_days <= 42, compute robust shrunk median ratio
        if lag_days <= 42:
            # Take the last min(4, n) observations
            k = min(4, n)
            recent = df.iloc[-k:]

            ratios = []

            for _, row in recent.iterrows():
                obs_date = row["date"]
                obs_value = float(row["admissions"])

                # Find closest observation to (obs_date - 365 days) within 14 days
                py_date = obs_date - pd.Timedelta(days=365)
                diffs = (df["date"] - py_date).abs()
                min_d = diffs.min()
                min_d_days = int(min_d.days)

                if min_d_days <= 14:
                    candidates = df[diffs == min_d]
                    prior_val = float(
                        candidates.sort_values("date").iloc[0]["admissions"]
                    )
                    if prior_val > 0:
                        ratios.append(obs_value / prior_val)

            # If at least 2 valid ratios exist, compute shrunk median ratio
            if len(ratios) >= 2:
                r0 = float(pd.Series(ratios).median())
                R = 1.0 + 0.6 * (r0 - 1.0)
                R = max(0.25, min(4.0, R))
                prediction = S * R
            else:
                prediction = S
        else:
            # Long-lag case: use S (seasonal naive)
            prediction = S

    # Final safety: ensure finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
