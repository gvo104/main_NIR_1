#!/usr/bin/env python3
"""
Multi-year recency-weighted seasonal anchor for weekly Florida influenza hospital admissions.

Mechanism:
- For short-lag origins (lag_days <= 28): prediction = last_value (persistence).
- For long-lag origins (lag_days > 28):
  1. For each prior year k in [1, 2], compute anchor_date_k = target_end_date - 365*k days.
  2. Collect all history rows with dates within +/-21 days of anchor_date_k.
  3. Compute a recency-weighted average: weight_k = 3 - k (so k=1 gets weight 2, k=2 gets weight 1).
  4. seasonal_anchor = sum(weight_k * mean(vals_k)) / sum(weight_k) over non-empty groups.
  5. prediction = 0.4 * last_value + 0.6 * seasonal_anchor.

Fallback: If no prior-year data is found in any window, fall back to the single nearest
point to (target_end_date - 365d). If still not found, prediction = last_value.

Deviation from parent: The parent uses a capped seasonal ratio (last_value * ratio).
This implementation instead uses a 40/60 blend of the last observed value with a
multi-year recency-weighted seasonal anchor, which is more robust to anomalous
single-year values and reduces sensitivity to noise in the ratio estimate.

No training, randomness, or network access required. Runtime is trivial.
"""

import json
import os
import math
import pandas as pd


def find_nearest_value(df, candidate_date):
    """Find the admissions value from the row with date closest to candidate_date.
    Ties broken by earlier date. Returns None if df is empty."""
    if df.empty:
        return None
    distances = (df["date"] - candidate_date).abs()
    min_dist = distances.min()
    candidates = df[distances == min_dist]
    best_row = candidates.sort_values("date").iloc[0]
    return float(best_row["admissions"])


def main():
    # Read input
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    if os.path.exists(history_path):
        df = pd.read_csv(history_path)
    else:
        df = pd.DataFrame(columns=["date", "admissions"])

    # Fallback: if history is empty or missing admissions column, output 0
    if df.empty or "admissions" not in df.columns:
        prediction = 0.0
    else:
        # Parse dates and coerce admissions to float
        df["date"] = pd.to_datetime(df["date"])
        df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

        # Sort by date and drop non-finite rows
        df = df.sort_values("date").reset_index(drop=True)
        df = df.dropna(subset=["date", "admissions"])
        df = df[df["admissions"].apply(math.isfinite)]

        if df.empty:
            prediction = 0.0
        else:
            # Get last observation
            last_row = df.iloc[-1]
            last_date = last_row["date"]
            last_value = float(last_row["admissions"])

            # Compute lag in days
            lag_days = (target_end_date - last_date).days

            if lag_days <= 28:
                # Short-lag: persistence
                prediction = last_value
            else:
                # Long-lag: multi-year recency-weighted seasonal anchor
                weighted_sum = 0.0
                weight_total = 0.0

                for k in [1, 2]:
                    anchor_date_k = target_end_date - pd.Timedelta(days=365 * k)
                    # Find all rows within 21 days of anchor_date_k
                    window_mask = (df["date"] - anchor_date_k).abs() <= pd.Timedelta(
                        days=21
                    )
                    vals_k = df.loc[window_mask, "admissions"].tolist()

                    if len(vals_k) > 0:
                        weight_k = 3 - k  # k=1 -> weight 2, k=2 -> weight 1
                        mean_k = sum(vals_k) / len(vals_k)
                        weighted_sum += weight_k * mean_k
                        weight_total += weight_k

                if weight_total > 0:
                    seasonal_anchor = weighted_sum / weight_total
                else:
                    # Fallback: single nearest point to (target_end_date - 365d)
                    fallback_date = target_end_date - pd.Timedelta(days=365)
                    seasonal_anchor = find_nearest_value(df, fallback_date)
                    if seasonal_anchor is None:
                        seasonal_anchor = last_value

                # 40/60 blend
                prediction = 0.4 * last_value + 0.6 * seasonal_anchor

            # Clip to nonnegative
            prediction = max(0.0, prediction)

    # Ensure it's finite
    if not math.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
