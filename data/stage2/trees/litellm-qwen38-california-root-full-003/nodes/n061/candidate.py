"""
Ratio-to-Prior-Year Seasonal Scale (n029-d001)

Mechanism:
- Read and sort history by date.
- Compute target_seasonal: the row closest to (target_end_date - 364 days) within 14 days.
- Short-lag branch (target_lag_days <= 28 and target_seasonal found):
  1. current = last row in history.
  2. prior = row closest to (current_date - 364 days) within 7 days.
  3. If prior exists, prior_adm >= max(20, 0.25 * target_seasonal), and prior_adm > 0:
     ratio = current_adm / prior_adm, clipped to [0.25, 3.0].
     prediction = target_seasonal * clipped_ratio.
  4. If current_adm == 0: prediction = target_seasonal.
  5. If no valid ratio (prior missing or conditions not met): prediction = target_seasonal.
- Long-lag branch (target_lag_days > 28) or target_seasonal missing:
  1. If target_seasonal available: prediction = target_seasonal.
  2. Else: median of rows from prior year with day-of-year within ±14 of target.
  3. Else: overall median of all admissions.
- Empty history: prediction = 0.
- Final value enforced finite and nonnegative.

Applicability:
- During active flu seasons with short lag, the current/prior-year ratio captures
  seasonal intensity changes (e.g., a milder current season). Multiplying the
  prior-year target-week value by this ratio aligns the forecast level with
  current-season intensity, reducing bias when the prior-year target is high
  or low relative to the current trajectory.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def find_closest_row(df, target_date, tolerance_days):
    """Find the row in df closest to target_date within tolerance_days.
    Returns the row as a Series, or None if no row is within tolerance."""
    if len(df) == 0:
        return None
    date_diff = (df["date"] - target_date).dt.days.abs()
    closest_idx = date_diff.idxmin()
    if int(date_diff.loc[closest_idx]) <= tolerance_days:
        return df.loc[closest_idx]
    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        # Compute target_seasonal: row closest to target_end_date - 364 within 14 days
        target_minus_364 = target_end_date - timedelta(days=364)
        target_seasonal_row = find_closest_row(df, target_minus_364, 14)
        target_seasonal = (
            float(target_seasonal_row["admissions"])
            if target_seasonal_row is not None
            else None
        )

        if target_lag_days <= 28 and target_seasonal is not None:
            # Short-lag ratio branch
            current_adm = float(df["admissions"].iloc[-1])
            current_date = df["date"].iloc[-1]

            if current_adm == 0:
                prediction = target_seasonal
            else:
                # Find prior: row closest to current_date - 364 within 7 days
                prior_target_date = current_date - timedelta(days=364)
                prior_row = find_closest_row(df, prior_target_date, 7)

                if prior_row is not None:
                    prior_adm = float(prior_row["admissions"])
                    # Check conditions for valid ratio
                    min_prior = max(20.0, 0.25 * target_seasonal)
                    if prior_adm >= min_prior and prior_adm > 0:
                        ratio = current_adm / prior_adm
                        ratio = float(np.clip(ratio, 0.25, 3.0))
                        prediction = target_seasonal * ratio
                    else:
                        prediction = target_seasonal
                else:
                    prediction = target_seasonal

        else:
            # Long-lag or target_seasonal missing
            if target_seasonal is not None:
                prediction = target_seasonal
            else:
                # Prior-year day-of-year median
                target_doy = target_end_date.dayofyear
                target_year = target_end_date.year
                prior_year = target_year - 1

                prior_year_mask = df["date"].dt.year == prior_year
                prior_year_df = df[prior_year_mask]

                if len(prior_year_df) > 0:
                    prior_year_doy = prior_year_df["date"].dt.dayofyear
                    doy_diff = (prior_year_doy - target_doy).abs()
                    doy_diff_wrapped = np.minimum(
                        doy_diff.values, 365 - doy_diff.values
                    )
                    matching = prior_year_df[doy_diff_wrapped <= 14]
                    if len(matching) > 0:
                        prediction = float(matching["admissions"].median())
                    else:
                        prediction = float(df["admissions"].median())
                else:
                    prediction = float(df["admissions"].median())

    # Enforce nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
