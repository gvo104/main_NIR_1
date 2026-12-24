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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 532.7142857142857, "summary": "A seasonal statistical model captures the recurring annual shape and projects the target week based on the full seasonal cycle, even when recent data is stale. Expected to outperform pure analogue w | SARIMA with Annual Seasonality (s=52) for NY influenza hospital admissions.\n\nMechanism: Fit SARIMA(p,0,q)(P,0,Q,52) models via grid search (p,q,P,Q in {0,1}),\nselect by AIC, and forecast h steps ahe"}, {"node_id": "n008", "status": "PASS", "mae": 349.74285714285713, "summary": "The SARIMA(s=52) is poorly identified on 83-138 rows and hurts both regimes. For the 28 short-lag origins (h=2), the last observation is a strong predictor of the target 2 weeks ahead. For the 7 lon | Lag-adaptive hybrid: persistence for short-lag, annual analogue for long-lag.\n\nMechanism:\n- Compute h = round((target_end_date - last_obs_date).days / 7), clamped to >= 1.\n- If h <= 4: use the last "}, {"node_id": "n019", "status": "PASS", "mae": 350.9655557186904, "summary": "For long-lag origins (h>4), replacing the single closest observation with a distance-weighted average of all observations within 21 days of the annual analogue date reduces variance from weekly nois | Weighted multi-point annual analogue for long-lag forecasting of weekly NY influenza\nhospital admissions.\n\nMechanism:\n- Compute h = max(1, round((target_end_date - last_obs_date).days / 7)).\n- If h "}, {"node_id": "n041", "status": "PASS", "mae": 347.14307321532453, "summary": "The relative peak intensity of the most recent season versus the prior season provides a multiplicative adjustment to the annual analogue. If the current season peaked higher than last year, the upc | Season-strength ratio scaling for long-lag forecasting of weekly NY influenza\nhospital admissions.\n\nMechanism:\n- Compute h = max(1, round((target_end_date - last_obs_date).days / 7)).\n- If h <= 4 (s"}]
```

# Selected parent result

```json
{"mae": 347.14307321532453, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Season-strength ratio scaling for long-lag forecasting of weekly NY influenza
hospital admissions.

Mechanism:
- Compute h = max(1, round((target_end_date - last_obs_date).days / 7)).
- If h <= 4 (short-lag): use persistence (forecast = last observed admissions).
- If h > 4 (long-lag):
    a) Compute analogue_date = target_end_date - 364 days.
    b) Find the single closest observation to analogue_date; call its value analogue_value.
    c) Define flu seasons: a season spans from the first Saturday on/after Oct 1
       to the last Saturday on/before May 31 of the following year. A date's season
       year is its calendar year if month >= 10, else its calendar year - 1.
    d) Identify the season containing the last observation (most_recent_season)
       and the immediately preceding season (prior_season).
    e) peak_most_recent = max admissions in most_recent_season rows.
    f) peak_prior = max admissions in prior_season rows.
    g) If peak_prior > 0 and peak_most_recent > 0:
         ratio = peak_most_recent / peak_prior
         forecast = analogue_value * ratio
    h) Fallback: if peak_prior == 0 or prior_season has no rows, forecast = analogue_value.
       If most_recent_season has no rows, forecast = 0.
- Clip to max(0, forecast).

Rationale: The parent uses only the absolute value at the annual analogue date,
ignoring whether the season that produced that analogue was stronger or weaker
than the most recently observed season. If the current season peaked higher than
last year, the upcoming season's value at the same calendar point is likely
proportionally higher. This multiplicative adjustment captures cross-season
magnitude information the parent discards.
"""

import json
import os
import numpy as np
import pandas as pd


def get_season_year(date):
    """Return the start year of the flu season containing this date.

    A flu season spans from the first Saturday on/after Oct 1 of year Y
    to the last Saturday on/before May 31 of year Y+1.
    Dates in Oct-Dec belong to the season starting that year.
    Dates in Jan-May belong to the season starting the previous year.
    """
    if date.month >= 10:
        return date.year
    else:
        return date.year - 1


def main():
    # Read inputs
    with open("./input/task.json") as f:
        task = json.load(f)

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Fallback for empty history
    if len(history) == 0:
        forecast = 0.0
    else:
        last_obs_date = history["date"].iloc[-1]
        admissions = history["admissions"].values.astype(float)

        # Compute horizon in weeks
        h = round((target_end_date - last_obs_date).days / 7)
        h = max(h, 1)

        if h <= 4:
            # Persistence: use last observed value
            forecast = float(admissions[-1])
        else:
            # Annual analogue with season-strength ratio scaling
            analogue_date = target_end_date - pd.Timedelta(days=364)

            # Find single closest observation to analogue_date
            date_diffs = (history["date"] - analogue_date).abs()
            closest_idx = date_diffs.idxmin()
            analogue_value = float(admissions[closest_idx])

            # Determine season year of last observation
            last_season_year = get_season_year(last_obs_date)

            # Build season masks for all observations
            season_years = np.array([get_season_year(d) for d in history["date"]])

            # Most recent season: same season year as last observation
            most_recent_mask = season_years == last_season_year

            # Prior season: immediately preceding season
            prior_season_year = last_season_year - 1
            prior_mask = season_years == prior_season_year

            if not most_recent_mask.any():
                # Should not happen since last observation is in this season
                forecast = 0.0
            elif not prior_mask.any():
                # No prior season data available
                forecast = analogue_value
            else:
                peak_most_recent = float(admissions[most_recent_mask].max())
                peak_prior = float(admissions[prior_mask].max())

                if peak_prior > 0 and peak_most_recent > 0:
                    ratio = peak_most_recent / peak_prior
                    forecast = analogue_value * ratio
                else:
                    # Fallback: zero or invalid peak
                    forecast = analogue_value

    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```
