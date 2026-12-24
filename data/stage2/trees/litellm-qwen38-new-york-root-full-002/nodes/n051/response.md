

```python
"""
Seasonal nudge on short-lag persistence for weekly NY influenza admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 60 (short-lag branch):
  1. persistence = last observed admissions value.
  2. Compute analogue_date = target_end_date - 364 days; find the closest
     observation to analogue_date (min |date - analogue_date|). If none
     within ±90 days, set analogue_val = persistence (no correction).
  3. Compute scale = clip(peak_current_year / peak_prev_year, 0.5, 2.0)
     where peak = max admissions in that calendar year from history.
     If either peak is 0 or missing, scale = 1.0.
  4. forecast = persistence + 0.2 * (analogue_val * scale - persistence).
  5. Clamp to >= 0.
- If lag_days > 60 (long-lag branch):
  1. Compute analogue_date = target_end_date - 364 days.
  2. Find the base analogue value using a windowed mean (±14 days) around
     analogue_date, with fallbacks to closest observation (±28 days),
     same-month previous year median, same-month any-year median, or
     overall median.
  3. Compute current_peak = max admissions in target_end_date.year.
  4. Compute prev_peak = max admissions in (target_end_date.year - 1).
  5. If both peaks > 0: scale = clip(current_peak / prev_peak, 0.5, 2.0);
     forecast = analogue_val * scale.
  6. Fallback: forecast = analogue_val (unscaled).
- Clamp forecast to >= 0.

Deviation from direction: None for the short-lag branch. The long-lag branch
retains the parent's windowed mean approach which is a strict improvement over
a single closest observation for that regime.
"""

import json
import os
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback for empty history (should not occur per spec)
    if df.empty:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Compute lag: how many days between the last observed date and target_end_date
    last_observed_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 60:
        # Short-lag branch: persistence with seasonal nudge
        persistence = float(df["admissions"].iloc[-1])

        # Step 2: Find closest observation to analogue_date within ±90 days
        analogue_date = target_end_date - pd.Timedelta(days=364)

        mask_90 = (df["date"] >= analogue_date - pd.Timedelta(days=90)) & (
            df["date"] <= analogue_date + pd.Timedelta(days=90)
        )

        if mask_90.any():
            candidates = df[mask_90].copy()
            candidates["diff"] = (candidates["date"] - analogue_date).abs()
            closest = candidates.loc[candidates["diff"].idxmin()]
            analogue_val = float(closest["admissions"])
        else:
            analogue_val = persistence  # no correction possible

        # Step 3: Compute scale from peak-to-peak ratio
        target_year = target_end_date.year
        prev_year = target_end_date.year - 1

        mask_current = df["date"].dt.year == target_year
        mask_prev = df["date"].dt.year == prev_year

        current_peak = (
            float(df.loc[mask_current, "admissions"].max())
            if mask_current.any()
            else 0.0
        )
        prev_peak = (
            float(df.loc[mask_prev, "admissions"].max()) if mask_prev.any() else 0.0
        )

        if current_peak > 0 and prev_peak > 0:
            scale = min(max(current_peak / prev_peak, 0.5), 2.0)
        else:
            scale = 1.0

        # Step 4: Mild seasonal nudge (20% weight toward scaled analogue)
        forecast = persistence + 0.2 * (analogue_val * scale - persistence)
    else:
        # Long-lag branch: annual analogue with seasonal intensity scaling
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Step 1: Find base analogue value (windowed mean with fallbacks)
        analogue_val = None

        # 1a: mean of all observations within ±14 days of analogue_date
        window_start = analogue_date - pd.Timedelta(days=14)
        window_end = analogue_date + pd.Timedelta(days=14)
        mask_14 = (df["date"] >= window_start) & (df["date"] <= window_end)
        if mask_14.any():
            analogue_val = float(df.loc[mask_14, "admissions"].mean())

        # 1b: closest single observation within ±28 days
        if analogue_val is None:
            mask_28 = (df["date"] >= analogue_date - pd.Timedelta(days=28)) & (
                df["date"] <= analogue_date + pd.Timedelta(days=28)
            )
            if mask_28.any():
                candidates = df[mask_28].copy()
                candidates["diff"] = (candidates["date"] - analogue_date).abs()
                closest = candidates.loc[candidates["diff"].idxmin()]
                analogue_val = float(closest["admissions"])

        # 1c: median of same calendar month in the previous year
        if analogue_val is None:
            target_month = target_end_date.month
            prev_year = target_end_date.year - 1
            mask_month_prev = (df["date"].dt.month == target_month) & (
                df["date"].dt.year == prev_year
            )
            if mask_month_prev.any():
                analogue_val = float(df.loc[mask_month_prev, "admissions"].median())

        # 1d: median of same calendar month (any year)
        if analogue_val is None:
            mask_month = df["date"].dt.month == target_end_date.month
            if mask_month.any():
                analogue_val = float(df.loc[mask_month, "admissions"].median())

        # 1e: median of all observations
        if analogue_val is None:
            analogue_val = float(df["admissions"].median())

        # Step 2: Compute seasonal intensity scaling
        target_year = target_end_date.year
        prev_year = target_end_date.year - 1

        mask_current = df["date"].dt.year == target_year
        mask_prev = df["date"].dt.year == prev_year

        current_peak = (
            float(df.loc[mask_current, "admissions"].max())
            if mask_current.any()
            else 0.0
        )
        prev_peak = (
            float(df.loc[mask_prev, "admissions"].max()) if mask_prev.any() else 0.0
        )

        if current_peak > 0 and prev_peak > 0:
            scale = min(max(current_peak / prev_peak, 0.5), 2.0)
            forecast = analogue_val * scale
        else:
            forecast = analogue_val

    # Ensure nonnegative and finite
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```