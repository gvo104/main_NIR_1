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
[{"node_id": "n000", "status": "PASS", "mae": 407.74285714285713, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 667.2857142857143, "summary": "Seasonal repetition: admissions at the same week last year approximate the target. Most plausible when seasonal pattern is stable year-over-year; works in both short and long lag regimes. | Annual Analogue forecast for weekly Florida influenza hospital admissions.\n\nMechanism: Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday).\nSearch history for that exact "}, {"node_id": "n004", "status": "PASS", "mae": 416.54285714285714, "summary": "For the 28 short-lag origins (14-day gap), the last observation is 1 week before target and is a far better predictor than the same-week-last-year value. Switching to persistence for short lag while | Lag-adaptive persistence/analogue switch for weekly Florida influenza hospital admissions.\n\nMechanism:\n1. Compute gap_days = (target_end_date - last_observation_date).days.\n2. If gap_days <= 28 (sho"}, {"node_id": "n010", "status": "PASS", "mae": 373.3058824129848, "summary": "Adjusting the last observation by the year-over-year seasonal ratio (analogue_target / analogue_last) captures both recent level and seasonal trend for short-lag origins, while max(persistence, anal | Seasonal ratio persistence with max-blend fallback for weekly Florida influenza hospital admissions.\n\nMechanism:\n1. Read task.json for target_end_date; read history.csv, sort by date.\n2. If history "}, {"node_id": "n023", "status": "PASS", "mae": 372.482574142308, "summary": "Replacing max(last_obs, at) with a proximity-weighted average of history values within +/-21 days of the annual analogue date gives a more stable peak estimate for the 7 long-lag origins, avoiding o | Seasonal neighbourhood weighted average for long-lag origins in weekly Florida\ninfluenza hospital admissions forecasting.\n\nMechanism:\n1. Read task.json for target_end_date; read history.csv, sort by"}]
```

# Selected parent result

```json
{"mae": 372.482574142308, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Seasonal neighbourhood weighted average for long-lag origins in weekly Florida
influenza hospital admissions forecasting.

Mechanism:
1. Read task.json for target_end_date; read history.csv, sort by date.
2. If history is empty, write 0.0 and exit.
3. Compute last_obs_date, last_obs, and gap_days = (target_end_date - last_obs_date).days.
4. Short lag (gap_days <= 28):
   - at = find_analogue(target_end_date)  (last year's value at target week)
   - al = find_analogue(last_obs_date)    (last year's value at last observed week)
   - If both found and al > 0: forecast = last_obs * (at / al)
   - Otherwise: forecast = last_obs (persistence fallback)
5. Long lag (gap_days > 28):
   - analogue_date = target_end_date - 364 days
   - Find all history rows with dates within +/-21 days of analogue_date
   - If found: compute proximity weights w_i = 1/(1 + |date_i - analogue_date|.days / 7.0)
     forecast = sum(w_i * obs_i) / sum(w_i)
   - If not found: forecast = last_obs
6. Clamp forecast to max(0.0, forecast).
7. Write {"prediction": forecast} to ./working/prediction.json.

Rationale: For long-lag origins (where the last observation is from a different
season, e.g., April data when forecasting November), the parent's max(last_obs, at)
can over-predict when last_obs is from a strong spring season. A proximity-weighted
average of the annual analogue neighbourhood is more stable and principled: it
captures the typical level around the target week last year without being skewed
by a single point or by an unrelated season's peak.

Deviation from parent: The parent used max(last_obs, at) for long-lag origins.
This version replaces that with a weighted average of all observations within
±21 days of the 52-week analogue date, giving more weight to closer dates.

Deterministic, no training. Well under 120 seconds.
"""

import json
import os
import pandas as pd


def find_analogue(df, date):
    """
    Find the analogue value for a given date.
    Computes lookup = date - 364 days (52 weeks, preserves day-of-week).
    Searches for exact date match; if not found, searches within +/-14 days
    for the nearest available date.
    Returns the admissions value as float, or None if no match found.
    """
    lookup = date - pd.Timedelta(days=364)

    # Primary: exact date match
    exact = df[df["date"] == lookup]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # Fallback: search +/-14 days for nearest available date
    lower = lookup - pd.Timedelta(days=14)
    upper = lookup + pd.Timedelta(days=14)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    candidates = df[mask].copy()

    if len(candidates) > 0:
        candidates["distance"] = (candidates["date"] - lookup).abs()
        candidates = candidates.sort_values("distance")
        return float(candidates.iloc[0]["admissions"])

    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: if history is empty, write 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Compute gap between last observation and target
    last_obs_date = df.iloc[-1]["date"]
    last_obs = float(df.iloc[-1]["admissions"])
    gap_days = (target_end_date - last_obs_date).days

    if gap_days <= 28:
        # Short lag: seasonal ratio adjustment (parent logic preserved)
        at = find_analogue(df, target_end_date)
        al = find_analogue(df, last_obs_date)

        if at is not None and al is not None and al > 0:
            forecast = last_obs * (at / al)
        else:
            # Fallback to persistence if analogue lookup fails
            forecast = last_obs
    else:
        # Long lag: proximity-weighted average around the annual analogue date
        analogue_date = target_end_date - pd.Timedelta(days=364)

        lower = analogue_date - pd.Timedelta(days=21)
        upper = analogue_date + pd.Timedelta(days=21)
        mask = (df["date"] >= lower) & (df["date"] <= upper)
        neighbourhood = df[mask].copy()

        if len(neighbourhood) > 0:
            # Compute distance in days from analogue_date
            neighbourhood["dist_days"] = (
                neighbourhood["date"] - analogue_date
            ).abs().dt.total_seconds() / 86400.0

            # Proximity weights: closer dates get higher weight
            neighbourhood["weight"] = 1.0 / (1.0 + neighbourhood["dist_days"] / 7.0)

            # Weighted average
            weighted_sum = (neighbourhood["weight"] * neighbourhood["admissions"]).sum()
            weight_total = neighbourhood["weight"].sum()
            forecast = float(weighted_sum / weight_total)
        else:
            # Fallback to persistence if no observations in the neighbourhood
            forecast = last_obs

    # Ensure nonnegative
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```
