"""
Seasonal ratio with week-over-week momentum correction for weekly Illinois influenza hospital admissions.

Mechanism: For short gaps (<=21 days between last observation and target end date),
computes a base forecast using the single-week seasonal ratio (last_val / prior_val)
applied to the previous-year target value. Then adds a momentum correction based on
the difference between this year's week-over-week growth rate and last year's
week-over-week growth rate, scaled by 0.5. This captures whether the current season
is accelerating or decelerating relative to the same period last year.

For large gaps (>21 days), uses the previous-year target value directly since recent
observations are from a different season.

Applicability: Most effective during active flu seasons when week-over-week changes
carry directional signal. The momentum term helps when the season is ramping up or
winding down at a different rate than last year.

Deviation: The momentum term is clipped to [-1.0, 1.0] to prevent extreme adjustments
when prior_prev_val or prev_val are very small (which would make growth rates
unreliable). This is a robustness measure that doesn't change the mechanism for
typical values where growth rates are in a reasonable range.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    task_path = "./input/task.json"
    with open(task_path, "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    history_path = "./input/history.csv"
    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only observations published by issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Handle edge case: empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Build date -> value mapping
    date_to_val = {}
    for _, row in df.iterrows():
        date_to_val[row["date"]] = float(row["admissions"])

    all_dates = df["date"].tolist()
    last_date = all_dates[-1]
    last_val = date_to_val[last_date]

    # Helper: get value at a target date with nearest-within-3-days tolerance
    def get_value(target_date):
        """Get value at target_date, allowing nearest within 3 days."""
        if target_date in date_to_val:
            return date_to_val[target_date]
        best_val = None
        best_dist = 4  # must be <= 3
        for d in all_dates:
            dist = abs((d - target_date).days)
            if dist <= 3 and dist < best_dist:
                best_dist = dist
                best_val = date_to_val[d]
        return best_val

    # Compute gap in days
    gap = (target_end_date - last_date).days

    # Compute target_prior: value at target_end_date - 364 days
    target_prior_date = target_end_date - pd.Timedelta(days=364)
    target_prior = get_value(target_prior_date)

    # Fallback function
    def fallback():
        if last_val is not None and np.isfinite(last_val):
            return max(0.0, float(last_val))
        return 0.0

    if gap <= 21:
        # Short-lag branch: single-week seasonal ratio with momentum correction
        # Compute prior_val: value at last_date - 364d
        prior_date = last_date - pd.Timedelta(days=364)
        prior_val = get_value(prior_date)

        # Compute base forecast
        if (
            prior_val is not None
            and prior_val > 0
            and target_prior is not None
            and target_prior > 0
        ):
            ratio = last_val / prior_val
            ratio = float(np.clip(ratio, 0.25, 4.0))
            base = target_prior * ratio
        else:
            base = last_val

        # Compute momentum correction
        prev_date = last_date - pd.Timedelta(days=7)
        prev_val = get_value(prev_date)

        prior_prev_date = last_date - pd.Timedelta(days=364 + 7)
        prior_prev_val = get_value(prior_prev_date)

        if (
            prev_val is not None
            and prev_val > 0
            and prior_prev_val is not None
            and prior_prev_val > 0
            and prior_val is not None
            and prior_val > 0
        ):
            this_growth = last_val / prev_val
            last_growth = prior_val / prior_prev_val
            momentum = this_growth - last_growth
            # Clip momentum to [-1.0, 1.0] for robustness
            momentum = float(np.clip(momentum, -1.0, 1.0))
            prediction = base * (1.0 + 0.5 * momentum)
        else:
            prediction = base
    else:
        # Large gap branch: use previous-year target directly
        if target_prior is not None and target_prior >= 0:
            prediction = target_prior
        else:
            prediction = last_val

    # Clamp to finite nonnegative
    if not np.isfinite(prediction):
        prediction = fallback()
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
