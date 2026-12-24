"""
Geometric-mean week-over-week growth extrapolation.

Mechanism:
1. Read task.json for target_end_date; read history.csv sorted by date.
2. Compute lag_days = (target_end_date - last_observed_date).days.
3. If lag_days > 28: prediction = analogue_value (same fallback chain as parent:
   exact match, ±7 days, month median, last-52 median, 0).
4. If lag_days <= 28 (short-lag branch):
   a. Take the last 4 consecutive observations from history (or fewer if < 4 rows).
   b. If fewer than 3 observations: fall back to single YoY ratio
      (last_value / prior_year_value × analogue), or raw analogue if prior unavailable.
   c. Compute consecutive ratios: r_i = v[i] / v[i-1] for i from 1 to len-1.
   d. Filter: keep only ratios where v[i-1] > 0 (avoid division by zero).
   e. If no valid ratios: fall back to single YoY ratio or raw analogue.
   f. geo_mean = exp(mean(log(r_i)) for valid r_i).
   g. prediction = last_value * geo_mean.
5. Clamp prediction to [0, inf); replace NaN/inf with 0.
6. Write {"prediction": prediction} to ./working/prediction.json.

Applicability: During the flu season growth phase, the geometric mean of recent
week-over-week admission ratios extrapolated one week forward captures the
accelerating trajectory more responsively than a static seasonal analogy.
This is particularly useful during rapid ramp-up weeks where the current
season's growth pace differs from last year's.

Deviation: None from the planner direction.
"""

import json
import os
import math
import numpy as np
import pandas as pd


def find_value_near_date(df, target_date, tolerance_days=7):
    """Find value at target_date using exact match or within ±tolerance_days.
    Returns None if no match found."""
    if len(df) == 0:
        return None

    # Exact match
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        val = float(exact.iloc[0]["admissions"])
        if np.isfinite(val):
            return val
        return None

    # Within tolerance
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=tolerance_days)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        val = float(df.loc[closest_idx, "admissions"])
        if np.isfinite(val):
            return val
    return None


def find_analogue_value(df, target_end_date):
    """Find the annual analogue value with full fallback chain."""
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Fallback 1: Exact match
    exact = df[df["date"] == analogue_date]
    if len(exact) > 0:
        val = float(exact.iloc[0]["admissions"])
        if np.isfinite(val):
            return val

    # Fallback 2: Closest date within ±7 days
    date_diffs = (df["date"] - analogue_date).abs()
    mask = date_diffs <= pd.Timedelta(days=7)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        val = float(df.loc[closest_idx, "admissions"])
        if np.isfinite(val):
            return val

    # Fallback 3: Median of rows in same calendar month ±1 month of previous year
    target_month = target_end_date.month
    prev_year = target_end_date.year - 1
    months_in_range = set()
    for offset in [-1, 0, 1]:
        m = (target_month + offset - 1) % 12 + 1
        months_in_range.add(m)

    mask3 = (df["date"].dt.month.isin(months_in_range)) & (
        df["date"].dt.year == prev_year
    )
    candidates3 = df[mask3]
    if len(candidates3) > 0:
        val = float(candidates3["admissions"].median())
        if np.isfinite(val):
            return val

    # Fallback 4: Median of last 52 rows
    last52 = df.tail(52)
    if len(last52) > 0:
        val = float(last52["admissions"].median())
        if np.isfinite(val):
            return val

    # Final fallback
    return 0.0


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")
    df = df.dropna(subset=["admissions"]).reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    last_observed_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_observed_date).days

    if lag_days > 28:
        # Long-lag branch: use analogue value directly
        prediction = find_analogue_value(df, target_end_date)
    else:
        # Short-lag branch: geometric mean of week-over-week ratios
        n = min(4, len(df))
        last_n = df.tail(n).reset_index(drop=True)

        if n < 3:
            # Fewer than 3 observations: fall back to single YoY ratio
            last_value = float(df["admissions"].iloc[-1])
            prior_year_date = last_observed_date - pd.Timedelta(days=364)
            prior_year_value = find_value_near_date(
                df, prior_year_date, tolerance_days=7
            )

            if (
                prior_year_value is not None
                and np.isfinite(prior_year_value)
                and prior_year_value > 0
            ):
                ratio = last_value / prior_year_value
                analogue_value = find_analogue_value(df, target_end_date)
                prediction = analogue_value * ratio
            else:
                prediction = find_analogue_value(df, target_end_date)
        else:
            # Compute consecutive ratios from last 4 observations
            values = last_n["admissions"].values
            ratios = []
            for i in range(1, len(values)):
                if (
                    values[i - 1] > 0
                    and np.isfinite(values[i - 1])
                    and np.isfinite(values[i])
                ):
                    r = values[i] / values[i - 1]
                    if r > 0 and np.isfinite(r):
                        ratios.append(r)

            if len(ratios) > 0:
                geo_mean = math.exp(np.mean(np.log(ratios)))
                last_value = float(values[-1])
                prediction = last_value * geo_mean
            else:
                # No valid ratios: fall back to single YoY ratio
                last_value = float(df["admissions"].iloc[-1])
                prior_year_date = last_observed_date - pd.Timedelta(days=364)
                prior_year_value = find_value_near_date(
                    df, prior_year_date, tolerance_days=7
                )

                if (
                    prior_year_value is not None
                    and np.isfinite(prior_year_value)
                    and prior_year_value > 0
                ):
                    ratio = last_value / prior_year_value
                    analogue_value = find_analogue_value(df, target_end_date)
                    prediction = analogue_value * ratio
                else:
                    prediction = find_analogue_value(df, target_end_date)

    # Ensure finite and nonnegative
    prediction = float(prediction)
    if not np.isfinite(prediction) or np.isnan(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
