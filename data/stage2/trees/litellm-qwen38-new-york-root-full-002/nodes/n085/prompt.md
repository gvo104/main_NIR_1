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

sample_id: n085. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n041-d001", "hypothesis": "For h>4 origins (7 of 35), the single-peak ratio (max_current/max_prior) is sensitive to one anomalous week. Replacing max with the median of the top-3 values in each season reduces variance in the ratio, giving a more stable multiplicative adjustment. Expected to reduce MAE on long-lag origins where a single spike or dip in either season distorts the peak ratio.", "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. Compute h = max(1, round((target_end_date - last_obs_date).days / 7)). 3. If h <= 4: forecast = last_obs (persistence, unchanged from parent). 4. If h > 4: (a) analogue_date = target_end_date - Timedelta(days=364); (b) find closest observation → analogue_value; (c) determine most_recent_season and prior_season using the same season-year logic as the parent; (d) for each season, sort admissions descending, take top min(3, len) values, compute their median → robust_peak; (e) if the season has 0 rows, that robust_peak = 0; if it has 1-2 rows, use their mean; (f) if robust_peak_prior > 0 and robust_peak_current > 0: ratio = robust_peak_current / robust_peak_prior; forecast = analogue_value * ratio; else: forecast = analogue_value. 5. Clip to max(0, forecast). Required inputs: history.csv, task.json. Fallback: if prior season has no rows, forecast = analogue_value. If most recent season has no rows, forecast = 0.", "rationale": "In the long_lag case, the most recent season (2023-2024) has top values 411, 392, 366. The parent uses max=411 for the ratio. The median of top-3 is 392, a 4.6% reduction. If the prior season's peak was similarly noisy, using median-of-top-3 on both sides stabilizes the ratio. With only 7 long-lag origins, each one contributes ~1/5 of the total MAE weight, so reducing error on any of them has outsized impact.", "title": "Median-of-top-3 season-strength ratio for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-06", "2024-03-30", "2024-04-13"], "expected": "The most-recent-season robust peak is median(411,392,366)=392 instead of the parent's max=411, yielding a ratio ≈4.6% lower and a forecast ≈4.6% below the parent's on this case."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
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
