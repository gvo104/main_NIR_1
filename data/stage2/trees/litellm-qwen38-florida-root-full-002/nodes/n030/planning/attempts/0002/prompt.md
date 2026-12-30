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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 407.74285714285713, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 407.74285714285713, "summary": "Short-term persistence: the most recent admission count is the best single predictor for the next week. Most plausible in short-lag regime (14 days); degrades sharply for long lags where the last ob | Naive Last Observed Value forecast for weekly Florida influenza hospital admissions.\n\nMechanism: The forecast is the admissions value from the last row of history.csv,\nclipped to be nonnegative. Thi"}, {"node_id": "n006", "status": "PASS", "mae": 667.2857142857143, "summary": "Florida influenza admissions repeat by calendar week, so the nearest prior-year admission count to target_end_date is a stronger seasonal signal than the last released value. This should reduce MAE  | Nearest prior-year weekly anchor forecast for weekly Florida influenza hospital admissions.\n\nMechanism: The forecast is the admissions value from the history date closest to\n(target_end_date - 365 d"}, {"node_id": "n014", "status": "PASS", "mae": 416.54285714285714, "summary": "The 28 short-lag origins (14-day gap) are better forecast by the last observed value because the current season's trajectory is captured by recent data. The 7 long-lag origins (161–203 day gap) bene | Lag-aware hybrid forecast for weekly Florida influenza hospital admissions.\n\nMechanism: A discrete switch on the staleness gap (days between the last\nobserved date and target_end_date):\n  - If gap <"}, {"node_id": "n030", "status": "PASS", "mae": 423.37955721995814, "summary": "The ratio of consecutive season peaks captures the year-over-year change in flu severity. Multiplying the prior-year seasonal anchor by this ratio should produce a more accurate long-lag forecast th | Season-over-season ratio adjustment for long-lag Florida influenza forecasts.\n\nMechanism:\n  - If gap (target_end_date - last_observed_date) <= 28 days: use persistence\n    (last observed value), bec"}]
```

# Selected parent result

```json
{"mae": 423.37955721995814, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Season-over-season ratio adjustment for long-lag Florida influenza forecasts.

Mechanism:
  - If gap (target_end_date - last_observed_date) <= 28 days: use persistence
    (last observed value), because the current season's trajectory is captured
    by recent data.
  - If gap > 28 days:
    1. Assign each observation to a flu season (Oct-Apr grouping):
       season = year of (date if month >= 9 else date - 1 year)
    2. Find the two most recent distinct seasons present in the data.
    3. Compute peak_current = max admissions in the most recent season;
       peak_prior = max admissions in the prior season.
    4. ratio = peak_current / peak_prior.
    5. Find the nearest prior-year value to target_end_date (seasonal anchor).
    6. forecast = seasonal_anchor * ratio.

Rationale: The parent's raw prior-year seasonal anchor (e.g., 652) can
over- or under-predict when the current season is running at a different
intensity than the prior one. Multiplying by the ratio of consecutive
season peaks adjusts for this year-over-year change in flu severity.

Fallbacks:
  - Fewer than 2 rows: output 0.0.
  - Fewer than 2 distinct seasons: use persistence.
  - peak_prior == 0: use persistence.

No training, randomness, or network access required. Runtime is trivial.
"""

import json
import os
import math
import pandas as pd


def assign_season(date):
    """Assign a date to its flu season (Oct-Apr grouping)."""
    if date.month >= 9:
        return date.year
    else:
        return date.year - 1


def main():
    # Read input
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    if os.path.exists(history_path):
        df = pd.read_csv(history_path)
    else:
        df = pd.DataFrame(columns=["date", "admissions"])

    # Fallback: if history is empty or missing admissions column, output 0
    if df.empty or "admissions" not in df.columns:
        prediction = 0.0
    else:
        # Parse dates and coerce admissions to float
        df["date"] = pd.to_datetime(df["date"])
        df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

        # Sort by date and drop nonfinite rows
        df = df.sort_values("date").reset_index(drop=True)
        df = df.dropna(subset=["date", "admissions"])
        df = df[df["admissions"].apply(math.isfinite)]

        if df.empty or len(df) < 2:
            prediction = 0.0
        else:
            # Compute last_date and last_value
            last_date = df["date"].iloc[-1]
            last_value = float(df["admissions"].iloc[-1])

            # Compute gap in days
            gap = (target_end_date - last_date).days

            if gap <= 28:
                # Persistence: use last observed value
                prediction = last_value
            else:
                # Long-lag branch: season-over-season ratio adjustment
                # Assign each row to a flu season
                df["season"] = df["date"].apply(assign_season)

                # Get unique seasons sorted
                seasons = sorted(df["season"].unique())

                if len(seasons) < 2:
                    # Fallback to persistence
                    prediction = last_value
                else:
                    # Two most recent seasons
                    current_season = seasons[-1]
                    prior_season = seasons[-2]

                    # Compute peaks
                    peak_current = float(
                        df[df["season"] == current_season]["admissions"].max()
                    )
                    peak_prior = float(
                        df[df["season"] == prior_season]["admissions"].max()
                    )

                    if peak_prior == 0:
                        # Fallback to persistence
                        prediction = last_value
                    else:
                        ratio = peak_current / peak_prior

                        # Find the nearest prior-year value to target_end_date
                        candidate = target_end_date - pd.Timedelta(days=365)
                        distances = (df["date"] - candidate).abs()
                        min_dist = distances.min()
                        candidates = df[distances == min_dist]
                        # Break ties by earlier date
                        best_row = candidates.sort_values("date").iloc[0]
                        seasonal_anchor = float(best_row["admissions"])

                        prediction = seasonal_anchor * ratio

            # Clip to nonnegative
            prediction = max(0.0, prediction)

    # Ensure it's finite
    if not math.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
