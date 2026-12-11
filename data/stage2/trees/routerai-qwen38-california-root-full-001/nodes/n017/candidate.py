"""
Weekly CA influenza hospital admissions forecasting with seasonal peak ratio
scaling for long-lag origins.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short lag):
  * Take the last min(6, n) observations.
  * Fit a linear OLS trend using actual day-offsets.
  * If slope > 0, blend 50/50 with persistence; else use persistence only.
- If lag_days > 28 (long lag):
  * Identify the most recent flu season: scan backward from the last date,
    find the contiguous block where admissions > baseline (10th percentile
    of all values, or 50 if n < 20). Peak = current_peak.
  * Identify the prior season: continue scanning backward past off-season
    values (<= baseline). A gap > 42 days between consecutive observations
    also marks a definitive season boundary. The next contiguous block of
    values > baseline is the prior season. Peak = prior_peak.
  * If both peaks found and prior_peak > 0: ratio = current_peak / prior_peak,
    clamped to [0.5, 2.0].
  * Find the prior-year target-week observation (nearest to target_end_date
    - 364 days within 7 days).
  * If found: prediction = prior_year_value * ratio.
  * Fallback: if prior-year value not found within 7 days, use median * ratio.
  * If peaks cannot be determined (insufficient history), fall back to
    prior-year value or median (parent's original logic).

Applicability: Flu season intensity shows partial year-to-year persistence.
Scaling the prior-year target-week value by the ratio of the most recent
season's peak to the prior season's peak adjusts for inter-season intensity
changes, improving the 7 long-lag origins where a single prior-year point
ignores seasonal magnitude shifts.

Deviation: Since the data has no gaps > 7 days (confirmed by the problem
statement), the gap > 42 days condition serves as a safeguard but the
primary season boundary detection relies on values dropping below baseline.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            # Short lag: linear trend blended with persistence
            window_size = min(6, n)
            window = df.iloc[-window_size:].reset_index(drop=True)
            w_n = len(window)

            if w_n >= 3:
                first_date_in_window = window["date"].iloc[0]
                x = (window["date"] - first_date_in_window).dt.days.astype(float).values
                y = window["admissions"].astype(float).values

                try:
                    coeffs = np.polyfit(x, y, 1)
                    b_slope = coeffs[0]
                    a_intercept = coeffs[1]

                    if not (np.isfinite(b_slope) and np.isfinite(a_intercept)):
                        raise ValueError("Non-finite coefficients")

                    x_target = (target_end_date - first_date_in_window).days
                    trend_pred = a_intercept + b_slope * x_target
                    trend_pred = max(0.0, trend_pred)

                    if b_slope > 0:
                        prediction = 0.5 * trend_pred + 0.5 * last_value
                    else:
                        prediction = last_value
                except Exception:
                    prediction = last_value
            else:
                prediction = last_value
        else:
            # Long lag: seasonal peak ratio scaling
            values = df["admissions"].values.astype(float)
            dates = df["date"].values

            # Determine baseline
            if n < 20:
                baseline = 50.0
            else:
                baseline = float(np.percentile(values, 10))

            # Step 1: Find current season (contiguous block from end where values > baseline)
            current_start = n - 1
            while current_start > 0 and values[current_start] > baseline:
                current_start -= 1
            # If values[current_start] > baseline, the block extends to index 0
            if current_start == 0 and values[0] > baseline:
                current_block_start = 0
            else:
                current_block_start = current_start + 1

            current_peak = float(np.max(values[current_block_start:]))

            # Step 2: Find prior season
            prior_peak = None
            i = (
                current_block_start - 1
            )  # Start scanning from just before current season

            # Skip off-season values (<= baseline), checking for gap > 42 days
            while i >= 0:
                if i < n - 1:
                    gap_days = (
                        pd.Timestamp(dates[i + 1]) - pd.Timestamp(dates[i])
                    ).days
                    if gap_days > 42:
                        # Definitive season boundary; prior season must be before this gap
                        # Look for a block of values > baseline at indices 0..i
                        j = i
                        while j >= 0 and values[j] <= baseline:
                            j -= 1
                        if j >= 0:
                            prior_end = j
                            prior_start = j
                            while prior_start > 0 and values[prior_start] > baseline:
                                prior_start -= 1
                            prior_peak = float(
                                np.max(values[prior_start : prior_end + 1])
                            )
                        break
                if values[i] <= baseline:
                    i -= 1
                else:
                    # Found the end of the prior season
                    prior_end = i
                    prior_start = i
                    while prior_start > 0 and values[prior_start] > baseline:
                        prior_start -= 1
                    prior_peak = float(np.max(values[prior_start : prior_end + 1]))
                    break

            # Step 3: Compute ratio if both peaks available
            ratio = None
            if prior_peak is not None and prior_peak > 0:
                ratio = current_peak / prior_peak
                ratio = max(0.5, min(2.0, ratio))

            # Step 4: Find prior-year target-week observation
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - prior_year_target).abs()
            min_diff_pos = int(date_diffs.values.argmin())
            min_diff = date_diffs.iloc[min_diff_pos]

            if min_diff <= pd.Timedelta(days=7):
                prior_year_value = float(df["admissions"].iloc[min_diff_pos])
                if ratio is not None:
                    prediction = prior_year_value * ratio
                else:
                    prediction = prior_year_value
            else:
                # Fallback: median * ratio, or just median if no ratio
                median_val = float(np.median(values))
                if ratio is not None:
                    prediction = median_val * ratio
                else:
                    prediction = median_val

    # Ensure nonnegative and finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
