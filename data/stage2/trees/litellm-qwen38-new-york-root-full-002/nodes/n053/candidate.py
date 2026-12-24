"""
Long-lag analogue scaled by recent year-over-year ratio for weekly NY influenza admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 60 (short-lag): forecast = last admissions value (persistence).
- If lag_days > 60 (long-lag):
    1. target_analogue_date = target_end_date - 364 days
    2. base = value at target_analogue_date (exact, else closest within 14d, else closest within 28d)
    3. current = value at last_observed_date
    4. prev_date = last_observed_date - 364 days
    5. prev = value at prev_date (exact, else closest within 14d)
    6. If base, current, prev all finite and prev > 0 and current > 0:
       forecast = base * current / prev
    7. Else if base is finite: forecast = base
    8. Else fallback hierarchy:
       a. closest observation within 28 days of target_analogue_date
       b. median in target month previous year
       c. median in target month any year
       d. median of all observations
- Clamp to max(0.0, forecast); if not finite use 0.0.

Deviation from parent: The parent used a windowed mean around the analogue date for long-lag.
This implementation uses a single analogue value scaled by the year-over-year ratio of the
latest observation to its prior-year counterpart, which better captures current-year
seasonal intensity changes when the season is stronger or weaker than the prior year.
"""

import json
import os
import math
import pandas as pd


def find_closest(df, target_date, max_days):
    """Find the closest observation to target_date within max_days. Returns admissions value or None."""
    mask = (df["date"] >= target_date - pd.Timedelta(days=max_days)) & (
        df["date"] <= target_date + pd.Timedelta(days=max_days)
    )
    if not mask.any():
        return None
    candidates = df[mask].copy()
    candidates["diff"] = (candidates["date"] - target_date).abs()
    idx = candidates["diff"].idxmin()
    return float(candidates.loc[idx, "admissions"])


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    last_observed_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 60:
        # Short-lag: persistence (last observed value)
        forecast = float(df["admissions"].iloc[-1])
    else:
        # Long-lag: scaled analogue
        target_analogue_date = target_end_date - pd.Timedelta(days=364)

        # Find base: exact at target_analogue_date, else closest within 14d, else closest within 28d
        base = None
        mask_exact = df["date"] == target_analogue_date
        if mask_exact.any():
            base = float(df.loc[mask_exact, "admissions"].iloc[0])
        else:
            base = find_closest(df, target_analogue_date, 14)
            if base is None:
                base = find_closest(df, target_analogue_date, 28)

        # current = last observed value
        current = float(df["admissions"].iloc[-1])

        # Find prev: exact at prev_date, else closest within 14d
        prev_date = last_observed_date - pd.Timedelta(days=364)
        prev = None
        mask_prev_exact = df["date"] == prev_date
        if mask_prev_exact.any():
            prev = float(df.loc[mask_prev_exact, "admissions"].iloc[0])
        else:
            prev = find_closest(df, prev_date, 14)

        # Apply scaling
        if base is not None and current is not None and prev is not None:
            if prev > 0 and current > 0:
                forecast = base * current / prev
            else:
                forecast = base
        elif base is not None:
            forecast = base
        else:
            # Fallback hierarchy
            forecast = find_closest(df, target_analogue_date, 28)
            if forecast is None:
                target_month = target_end_date.month
                prev_year = target_end_date.year - 1
                mask_mp = (df["date"].dt.month == target_month) & (
                    df["date"].dt.year == prev_year
                )
                if mask_mp.any():
                    forecast = float(df.loc[mask_mp, "admissions"].median())
            if forecast is None:
                mask_m = df["date"].dt.month == target_end_date.month
                if mask_m.any():
                    forecast = float(df.loc[mask_m, "admissions"].median())
            if forecast is None:
                forecast = float(df["admissions"].median())

    # Clamp to nonnegative finite
    if not math.isfinite(forecast):
        forecast = 0.0
    forecast = max(0.0, float(forecast))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
