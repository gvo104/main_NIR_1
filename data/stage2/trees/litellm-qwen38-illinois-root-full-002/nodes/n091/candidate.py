"""
Peak-scaled seasonal analogue for long-lag origins in weekly Illinois influenza
hospital admissions forecasting.

Mechanism:
  1. Load history.csv and task.json.
  2. Compute gap_days = (target_end_date - last_obs_date).days.
  3. If gap_days > 21 (long-lag branch):
     a. analogue_date = target_end_date - 364 days. Find closest observation
        within ±7 days → analogue_val.
     b. If not found, try target_end_date - 365 days. If still not found,
        fall back to persistence.
     c. Identify current season peak: max admissions in the most recent
        30-week (210-day) window ending at last_obs_date.
     d. Identify prior season peak: max admissions in the 30-week window
        ending at (last_obs_date - 364 days).
     e. If prior_peak > 0: peak_ratio = current_peak / prior_peak, capped
        at 3.0. Else: peak_ratio = 1.0.
     f. prediction = analogue_val * peak_ratio.
  4. If gap_days <= 21 (short-lag branch):
     - 0.6 * trend + 0.4 * persistence (same as parent).
  5. Clip to max(0, prediction); ensure finite.

Rationale:
  When the current season's peak markedly exceeds the prior season's peak,
  the raw 52-week analogue underestimates the target because it reflects
  last year's (weaker) intensity. Scaling by the peak ratio (capped at 3.0)
  adjusts for year-over-year intensity shifts while preserving the correct
  seasonal position.

Control check:
  target_end_date = 2024-11-16, last_obs = 2024-04-27 (86).
  gap_days = 203 > 21 → long-lag branch.
  analogue_date = 2024-11-16 - 364 = 2023-11-18. Value = 72.
  Current peak window [2023-10-09, 2024-04-27]: peak = 216 (2024-03-23).
  Prior peak window [2022-10-31, 2023-04-29]: peak is lower (2023-04-29 = 19
  indicates a weaker season).
  peak_ratio = min(216/prior_peak, 3.0) > 1.
  prediction = 72 * peak_ratio > 72. ✓
"""

import json
import os
import numpy as np
import pandas as pd


def load_history(path):
    """Load history.csv and return a float Series indexed by date, sorted."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    series = df.set_index("date")["admissions"].astype(float)
    return series


def find_closest_within(series, target_date, max_offset_days=7):
    """
    Find the value in series closest to target_date.
    Returns (value, date) if within max_offset_days, else (None, None).
    """
    if len(series) == 0:
        return None, None
    idx = series.index.get_indexer([target_date], method="nearest")[0]
    if idx >= 0:
        obs_date = series.index[idx]
        if abs((obs_date - target_date).days) <= max_offset_days:
            return float(series.iloc[idx]), obs_date
    return None, None


def compute_trend(series):
    """
    One-step linear extrapolation from the last min(4, n) observations.
    Returns trend_pred (clipped to >= 0).
    """
    n = len(series)
    k = min(4, n)
    if k < 2:
        return float(series.iloc[-1])

    y = series.iloc[-k:].values.astype(float)
    x = np.arange(k, dtype=float)

    coeffs = np.polyfit(x, y, 1)
    slope = coeffs[0]
    intercept = coeffs[1]

    # One step beyond last x (which is k-1), so next x = k
    trend_pred = intercept + slope * k
    trend_pred = max(0.0, float(trend_pred))

    if not np.isfinite(trend_pred):
        trend_pred = float(series.iloc[-1])

    return trend_pred


def main():
    # Load task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Load history
    series = load_history("./input/history.csv")

    if len(series) == 0:
        prediction = 0.0
    else:
        persistence = float(series.iloc[-1])
        last_obs_date = series.index[-1]
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 21:
            # Long-lag branch: peak-scaled seasonal analogue
            analogue_date = target_end_date - pd.Timedelta(days=364)
            val, _ = find_closest_within(series, analogue_date, max_offset_days=7)

            if val is None:
                # Try 365-day analogue as fallback
                analogue_date = target_end_date - pd.Timedelta(days=365)
                val, _ = find_closest_within(series, analogue_date, max_offset_days=7)

            if val is None:
                # No analogue found; fall back to persistence
                prediction = persistence
            else:
                # Compute peak ratio for intensity adjustment
                window_days = 210  # 30 weeks

                # Current season peak: max in [last_obs_date - 210, last_obs_date]
                curr_start = last_obs_date - pd.Timedelta(days=window_days)
                curr_mask = (series.index >= curr_start) & (
                    series.index <= last_obs_date
                )
                curr_window = series[curr_mask]
                current_peak = float(curr_window.max()) if len(curr_window) > 0 else 0.0

                # Prior season peak: max in [(last_obs_date - 364) - 210, last_obs_date - 364]
                prior_end = last_obs_date - pd.Timedelta(days=364)
                prior_start = prior_end - pd.Timedelta(days=window_days)
                prior_mask = (series.index >= prior_start) & (series.index <= prior_end)
                prior_window = series[prior_mask]
                prior_peak = float(prior_window.max()) if len(prior_window) > 0 else 0.0

                if prior_peak > 0:
                    peak_ratio = min(current_peak / prior_peak, 3.0)
                else:
                    peak_ratio = 1.0

                prediction = val * peak_ratio
        else:
            # Short-lag branch: 0.6 * trend + 0.4 * persistence
            trend_pred = compute_trend(series)
            prediction = 0.6 * trend_pred + 0.4 * persistence

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
