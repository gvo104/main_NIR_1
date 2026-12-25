# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released data overview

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

# Independent sample

sample_id: n084. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n041-d000", "hypothesis": "For h<=4 origins (28 of 35), the last observation's annual analogue and the target's annual analogue encode the seasonal trajectory between the two dates. Scaling the last observation by the ratio target_analogue/last_analogue projects the seasonal shape forward, capturing acceleration or deceleration that pure persistence discards. Expected to reduce MAE on in-season short-lag origins where values change rapidly week-to-week.", "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. Compute h = max(1, round((target_end_date - last_obs_date).days / 7)). 3. If h <= 4: (a) last_analogue_date = last_obs_date - Timedelta(days=364); (b) target_analogue_date = target_end_date - Timedelta(days=364); (c) find the observation closest to last_analogue_date → last_analogue_val; (d) find the observation closest to target_analogue_date → target_analogue_val; (e) if last_analogue_val >= 3 and target_analogue_val >= 3: forecast = last_obs * (target_analogue_val / last_analogue_val); else: forecast = last_obs (persistence fallback for off-season or sparse data). 4. If h > 4: use the parent's long-lag logic unchanged (annual analogue × peak ratio with fallbacks). 5. Clip forecast to max(0, forecast). Required inputs: history.csv, task.json. Fallback: if history is empty, forecast=0. If no observation within 21 days of an analogue date, treat that analogue value as 0 and fall back to persistence.", "rationale": "In the short_lag case, the last 6 values are 7,0,5,7,15,55 showing clear seasonal acceleration. The last obs (2024-11-09, value 55) has an annual analogue at 2023-11-11 (value 88), and the target (2024-11-23) has an annual analogue at 2023-11-25 (value 178). The seasonal ratio 178/88≈2.02 suggests the target should be roughly double the current value (~111), not the persistence value of 55. The parent discards this seasonal shape information entirely for short-lag.", "title": "Point-level seasonal scaling for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Forecast ≈ 55 × (178/88) ≈ 111, significantly above the persistence value of 55, because the seasonal ratio at these November dates is ≈2.0."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 347.14307321532453. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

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

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
