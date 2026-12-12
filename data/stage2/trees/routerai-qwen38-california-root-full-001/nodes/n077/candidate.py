"""
Weekly CA influenza hospital admissions forecasting.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short lag):
  * Set H = lag_days (the forecast horizon in days).
  * Compute parent_short: linear OLS trend on last 6 weeks, blended 50/50 with
    persistence if slope > 0, else persistence only.
  * Build current feature vector: values at last_date, last_date-7, last_date-14,
    last_date-21 (each found by nearest released row within 7 days).
  * Build candidate set from released history: for each released date d where
    d + H <= last_date, find y at nearest released date to d+H (within 7 days)
    and features at d, d-7, d-14, d-21 (each within 7 days). Skip if any missing.
  * Compute distance = sum of abs(cur_j - hist_j) / (1 + max(cur_j, hist_j))
    over 4 features. Select minimum distance (ties broken by earlier d).
  * Final prediction = 0.5 * analog_pred + 0.5 * parent_short.
- If lag_days > 28 (long lag):
  * Find nearest observation to target_end_date - 364 days within 7 days.
  * If found, use that value; else median of all admissions.
- If n == 0: prediction = 0.0.
- Clamp to [0, inf]. Ensure finite.

Applicability: The short-lag analog mechanism captures epidemic trajectory patterns
(acceleration, peaks, declines) that a simple linear trend would smooth over. By
finding the most similar recent 4-week pattern in released history and using its
realized H-day-ahead outcome, the forecast is tied to actual observed trajectories
rather than a parametric assumption.

Deviation from parent: The short-lag branch now blends the parent's linear trend
prediction with a nonparametric analog prediction based on pattern matching over
the last 4 weeks, as specified by direction n037-d001.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_value(df, target_date, max_diff_days=7):
    """Find the nearest released date to target_date within max_diff_days.
    Returns the admissions value as float, or None if not found."""
    date_diffs = (df["date"] - target_date).abs()
    min_diff_pos = int(date_diffs.values.argmin())
    min_diff = date_diffs.iloc[min_diff_pos]
    if min_diff <= pd.Timedelta(days=max_diff_days):
        return float(df["admissions"].iloc[min_diff_pos])
    return None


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
            H = lag_days  # forecast horizon in days

            # Step 1: Compute parent_short (same as parent's short-lag logic)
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
                        parent_short = 0.5 * trend_pred + 0.5 * last_value
                    else:
                        parent_short = last_value
                except Exception:
                    parent_short = last_value
            else:
                parent_short = last_value

            # Step 2: Build current feature vector
            # Offsets: 0, 7, 14, 21 days before last_date
            current_features = []
            features_ok = True
            for offset in [0, 7, 14, 21]:
                target_feat_date = last_date - pd.Timedelta(days=offset)
                val = find_nearest_value(df, target_feat_date, max_diff_days=7)
                if val is None:
                    features_ok = False
                    break
                current_features.append(val)

            # Step 3: Build candidate set and find best analog
            if features_ok:
                candidates = []
                for i in range(n):
                    d = df["date"].iloc[i]
                    # Check d + H <= last_date
                    if d + pd.Timedelta(days=H) > last_date:
                        continue

                    # Find y: admissions at nearest released date to d + H within 7 days
                    y_val = find_nearest_value(
                        df, d + pd.Timedelta(days=H), max_diff_days=7
                    )
                    if y_val is None:
                        continue

                    # Find historical features at d, d-7, d-14, d-21
                    hist_features = []
                    valid = True
                    for offset in [0, 7, 14, 21]:
                        feat_date = d - pd.Timedelta(days=offset)
                        fval = find_nearest_value(df, feat_date, max_diff_days=7)
                        if fval is None:
                            valid = False
                            break
                        hist_features.append(fval)

                    if not valid:
                        continue

                    candidates.append((d, hist_features, y_val))

                if len(candidates) > 0:
                    # Step 4: Compute distances and select best candidate
                    best_dist = float("inf")
                    best_d = None
                    best_y = None

                    for d, hist_feats, y_val in candidates:
                        dist = 0.0
                        for j in range(4):
                            cur_j = current_features[j]
                            hist_j = hist_feats[j]
                            denom = 1.0 + max(cur_j, hist_j)
                            dist += abs(cur_j - hist_j) / denom

                        if dist < best_dist or (
                            dist == best_dist and (best_d is None or d < best_d)
                        ):
                            best_dist = dist
                            best_d = d
                            best_y = y_val

                    analog_pred = best_y
                    prediction = 0.5 * analog_pred + 0.5 * parent_short

                    if not np.isfinite(prediction):
                        prediction = parent_short
                        if not np.isfinite(prediction):
                            prediction = last_value
                else:
                    prediction = parent_short
            else:
                prediction = parent_short

        else:
            # Long lag: unscaled prior-year value
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - prior_year_target).abs()
            min_diff_pos = int(date_diffs.values.argmin())
            min_diff = date_diffs.iloc[min_diff_pos]

            if min_diff <= pd.Timedelta(days=7):
                prediction = float(df["admissions"].iloc[min_diff_pos])
            else:
                prediction = float(np.median(df["admissions"].values.astype(float)))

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
