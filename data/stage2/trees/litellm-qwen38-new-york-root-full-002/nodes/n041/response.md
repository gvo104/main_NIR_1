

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