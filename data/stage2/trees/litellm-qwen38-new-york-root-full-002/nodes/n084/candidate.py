"""
Point-level seasonal scaling for short-lag forecasting of weekly NY influenza
hospital admissions.

Mechanism:
- Compute h = max(1, round((target_end_date - last_obs_date).days / 7)).
- If h <= 4 (short-lag):
    a) last_analogue_date = last_obs_date - 364 days
    b) target_analogue_date = target_end_date - 364 days
    c) Find the observation closest to last_analogue_date → last_analogue_val
    d) Find the observation closest to target_analogue_date → target_analogue_val
    e) If last_analogue_val >= 3 and target_analogue_val >= 3:
         forecast = last_obs * (target_analogue_val / last_analogue_val)
       Else: forecast = last_obs (persistence fallback)
- If h > 4 (long-lag): use annual analogue × peak ratio with fallbacks (same as parent).
- Clip to max(0, forecast).

Rationale: For short-horizon origins (h <= 4 weeks), the last observation's
annual analogue and the target's annual analogue encode the seasonal trajectory
between the two dates. Scaling the last observation by the ratio
target_analogue/last_analogue projects the seasonal shape forward, capturing
acceleration or deceleration that pure persistence discards. This is especially
useful during in-season periods where values change rapidly week-to-week.

Deviation from parent: The parent uses pure persistence for h <= 4. This
implementation replaces that with seasonal ratio scaling, which better captures
the directional trend implied by last year's data at the corresponding dates.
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


def find_closest_value(history_dates, history_values, target_date, max_days=21):
    """Find the value of the observation closest to target_date.

    Returns 0.0 if no observation within max_days of target_date.
    """
    date_diffs = (history_dates - target_date).abs()
    closest_idx = date_diffs.idxmin()
    closest_diff = date_diffs[closest_idx]
    if closest_diff > pd.Timedelta(days=max_days):
        return 0.0
    return float(history_values[closest_idx])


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
            # Point-level seasonal scaling for short-lag
            last_analogue_date = last_obs_date - pd.Timedelta(days=364)
            target_analogue_date = target_end_date - pd.Timedelta(days=364)

            last_analogue_val = find_closest_value(
                history["date"], admissions, last_analogue_date
            )
            target_analogue_val = find_closest_value(
                history["date"], admissions, target_analogue_date
            )

            if last_analogue_val >= 3 and target_analogue_val >= 3:
                forecast = float(admissions[-1]) * (
                    target_analogue_val / last_analogue_val
                )
            else:
                # Persistence fallback for off-season or sparse data
                forecast = float(admissions[-1])
        else:
            # Long-lag: annual analogue with season-strength ratio scaling
            analogue_date = target_end_date - pd.Timedelta(days=364)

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
