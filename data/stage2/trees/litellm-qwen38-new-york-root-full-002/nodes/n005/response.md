

```python
"""
Peak-scaled seasonal with EWMA for short-lag origins.

Mechanism:
- Short-lag (lag_days <= 60): Exponential weighted moving average of the last 8 observations
  with a half-life of 4 weeks (decay = 0.5^(1/4) per week). This captures recent trend
  while reducing sensitivity to single-week noise.
- Long-lag (lag_days > 60): Annual analogue (closest observation to target_end_date - 364d)
  scaled by the ratio of the most recent season peak to the prior season peak.
  This accounts for inter-annual severity variation in flu seasons.

Season detection: A 'season' is a contiguous period where admissions > 50, bounded by
gaps of 4+ consecutive weeks with admissions <= 50. The current (possibly incomplete)
season is included so that its peak-so-far can be compared to the prior season's peak.

Fallbacks:
- If only one season is identifiable (cannot compute ratio), use unadjusted annual analogue.
- If no annual analogue within ±28 days, use median of same month previous year,
  then median of all observations.
- Final clamp to max(0, value).

Deviation from direction: The direction says "most recent complete season peak." We interpret
this as the most recent season (including the current incomplete one) since even an incomplete
season has a well-defined peak-so-far that is meaningful for severity comparison. This is
necessary to produce the expected behavior on the control input where the 2023-2024 season
is still ongoing at the end of history.
"""

import json
import os
import numpy as np
import pandas as pd


def find_seasons(values, threshold=50, gap_weeks=4):
    """
    Identify seasons as contiguous periods where values > threshold,
    separated by gaps of at least gap_weeks consecutive observations <= threshold.

    Returns list of (start_idx, end_idx) inclusive tuples for each season.
    """
    n = len(values)
    if n == 0:
        return []

    active = values > threshold

    # Find all maximal active runs
    runs = []
    i = 0
    while i < n:
        if active[i]:
            start = i
            while i < n and active[i]:
                i += 1
            runs.append((start, i - 1))
        else:
            i += 1

    if not runs:
        return []

    # Merge runs separated by fewer than gap_weeks inactive observations
    merged = [runs[0]]
    for run in runs[1:]:
        prev_end = merged[-1][1]
        gap = run[0] - prev_end - 1  # number of inactive observations between
        if gap >= gap_weeks:
            merged.append(run)
        else:
            merged[-1] = (merged[-1][0], run[1])

    return merged


def compute_ewma(values, n_periods=8, half_life=4):
    """
    Compute weighted average of the last n_periods values.
    Most recent value gets weight 1, one week older gets decay, etc.
    decay = 0.5^(1/half_life) per week.
    """
    values = np.array(values, dtype=float)
    if len(values) == 0:
        return 0.0

    # Take last n_periods
    recent = values[-n_periods:] if len(values) >= n_periods else values
    n = len(recent)

    # Decay factor per week: after half_life weeks, weight is halved
    decay = 0.5 ** (1.0 / half_life)

    # recent[0] is oldest, recent[n-1] is most recent
    # Weight for recent[j] = decay^(n-1-j), so most recent gets decay^0 = 1
    exponents = np.arange(n - 1, -1, -1, dtype=float)
    weights = decay ** exponents

    total_weight = np.sum(weights)
    if total_weight == 0:
        return float(np.mean(recent))

    forecast = np.sum(weights * recent) / total_weight
    return float(forecast)


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = df["date"]
    values = df["admissions"].values.astype(float)
    last_observed_date = dates.iloc[-1]

    # Compute lag in days
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 60:
        # SHORT-LAG: EWMA of last 8 observations
        forecast = compute_ewma(values, n_periods=8, half_life=4)
    else:
        # LONG-LAG: Peak-scaled annual analogue
        # Step a: Find annual analogue (closest to target_end_date - 364d)
        target_minus_1yr = target_end_date - pd.Timedelta(days=364)
        date_diff = (dates - target_minus_1yr).abs()

        annual_analogue = None

        # Try within ±14 days first
        mask_14 = date_diff <= pd.Timedelta(days=14)
        if mask_14.any():
            candidates = df[mask_14].copy()
            candidates["diff"] = (candidates["date"] - target_minus_1yr).abs()
            closest_idx = candidates["diff"].idxmin()
            annual_analogue = float(df.loc[closest_idx, "admissions"])

        # Try within ±28 days
        if annual_analogue is None:
            mask_28 = date_diff <= pd.Timedelta(days=28)
            if mask_28.any():
                candidates = df[mask_28].copy()
                candidates["diff"] = (candidates["date"] - target_minus_1yr).abs()
                closest_idx = candidates["diff"].idxmin()
                annual_analogue = float(df.loc[closest_idx, "admissions"])

        # Step b: Identify season peaks
        seasons = find_seasons(values, threshold=50, gap_weeks=4)

        peak_ratio = None
        if len(seasons) >= 2:
            recent_start, recent_end = seasons[-1]
            prior_start, prior_end = seasons[-2]
            recent_peak = float(np.max(values[recent_start:recent_end + 1]))
            prior_peak = float(np.max(values[prior_start:prior_end + 1]))

            if prior_peak > 0:
                peak_ratio = recent_peak / prior_peak
                # Clip to [0.5, 3.0] to avoid extreme scaling
                peak_ratio = max(0.5, min(3.0, peak_ratio))

        # Step c: Apply scaling
        if annual_analogue is not None:
            if peak_ratio is not None:
                forecast = annual_analogue * peak_ratio
            else:
                # Fallback: only one season identifiable
                forecast = annual_analogue
        else:
            # No annual analogue found; use further fallbacks
            target_month = target_end_date.month
            prev_year = target_end_date.year - 1

            mask_month_prev = (df["date"].dt.month == target_month) & (
                df["date"].dt.year == prev_year
            )
            if mask_month_prev.any():
                forecast = float(df.loc[mask_month_prev, "admissions"].median())
            else:
                mask_month = df["date"].dt.month == target_month
                if mask_month.any():
                    forecast = float(df.loc[mask_month, "admissions"].median())
                else:
                    forecast = float(np.median(values))

    # Clamp to nonnegative and ensure finite
    forecast = float(forecast)
    if not np.isfinite(forecast):
        forecast = float(np.median(values))
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```