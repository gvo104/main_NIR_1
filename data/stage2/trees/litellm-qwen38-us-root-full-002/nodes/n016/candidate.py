"""
Recency-weighted YoY ratio for short lags.

Mechanism:
1. Compute analogue_date = target_end_date - 364 days (52 weeks, same day-of-week).
   Find the analogue value using a fallback chain:
   - Exact match at analogue_date
   - Closest date within ±7 days
   - Median of previous-year rows in target month ± 1 month
   - Median of last 52 rows
   - 0 (final fallback)

2. Compute lag_days = (target_end_date - last_observed_date).days.

3. If lag_days <= 28 (short-lag branch):
   - Take up to 8 most recent historical rows whose dates are within 56 days
     of last_date.
   - For each such row at date d with value v:
     * prior_date = d - 364 days
     * Look up prior value at prior_date (exact or within ±7 days)
     * If prior value is finite and > 0:
       ratio_i = v / prior_value
       weight_i = exp(-0.5 * floor((last_date - d).days / 7))
   - If sum of weights > 0:
     weighted_ratio = sum(w_i * r_i) / sum(w_i)
     prediction = analogue_value * weighted_ratio
   - Else fall back to parent single last-observation ratio (if its prior
     value is > 0), otherwise raw analogue_value.

4. If lag_days > 28: prediction = analogue_value (no ratio applied).

5. Clamp to [0, inf), replace NaN/inf with 0.

Applicability: For short-lag origins (≤28 days), the current season's amplitude
is better estimated by several recent current/prior-year ratios than by the
last observation alone. The recency weighting gives more influence to the most
recent pairs while still capturing the trend over the past ~8 weeks.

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

    # Ensure admissions are numeric
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")
    df = df.dropna(subset=["admissions"]).reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Step 1: Compute analogue value
    analogue_value = find_analogue_value(df, target_end_date)

    # Step 2: Compute lag between last observation and target
    last_observed_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_observed_date).days

    # Step 3: Apply YoY ratio logic
    if lag_days <= 28:
        # Short-lag branch: recency-weighted ratio from up to 8 recent rows
        # Take up to 8 most recent rows within 56 days of last_date
        cutoff = last_observed_date - pd.Timedelta(days=56)
        recent_mask = (df["date"] >= cutoff) & (df["date"] <= last_observed_date)
        recent_df = df[recent_mask].tail(8).reset_index(drop=True)

        weighted_sum = 0.0
        weight_total = 0.0

        for i in range(len(recent_df)):
            d = recent_df.loc[i, "date"]
            v = float(recent_df.loc[i, "admissions"])

            if not np.isfinite(v) or v < 0:
                continue

            prior_date = d - pd.Timedelta(days=364)
            prior_value = find_value_near_date(df, prior_date, tolerance_days=7)

            if prior_value is not None and np.isfinite(prior_value) and prior_value > 0:
                ratio = v / prior_value
                weeks_ago = math.floor((last_observed_date - d).days / 7)
                weight = math.exp(-0.5 * weeks_ago)
                weighted_sum += weight * ratio
                weight_total += weight

        if weight_total > 0:
            weighted_ratio = weighted_sum / weight_total
            prediction = analogue_value * weighted_ratio
        else:
            # Fallback: parent single last-observation ratio
            last_obs_value = float(df["admissions"].iloc[-1])
            prior_year_date = last_observed_date - pd.Timedelta(days=364)
            prior_year_value = find_value_near_date(
                df, prior_year_date, tolerance_days=7
            )

            if (
                prior_year_value is not None
                and np.isfinite(prior_year_value)
                and prior_year_value > 0
            ):
                ratio = last_obs_value / prior_year_value
                prediction = analogue_value * ratio
            else:
                prediction = analogue_value
    else:
        # Long lag: no ratio applied
        prediction = analogue_value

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
