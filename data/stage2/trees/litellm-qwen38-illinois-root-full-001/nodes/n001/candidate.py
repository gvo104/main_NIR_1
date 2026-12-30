#!/usr/bin/env python3
"""
Annual Analogue forecast for weekly Illinois influenza hospital admissions.

Mechanism: The forecast is the observed admissions value from the same calendar
position last year (target_end_date - 364 days). This exploits the strong annual
seasonality in flu admissions. In long-lag regimes (where no recent in-season
data exists), this is the primary signal. In short-lag regimes, it provides a
seasonal baseline.

Fallbacks:
- If no observation within ±7 days of anchor, expand search to ±14 days.
- If still none, use median of observations in the same calendar month of the
  prior year.
- If still none, use overall median of available history.
- Clamp to max(0, value).
"""

import json
import os
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute anchor: target_end_date - 364 days (52 weeks)
    anchor = target_end_date - pd.Timedelta(days=364)

    # Compute absolute day differences from anchor
    date_diffs = (df["date"] - anchor).abs()

    forecast = None

    # Try ±7 days first
    mask_7 = date_diffs <= pd.Timedelta(days=7)
    if mask_7.any():
        candidates = df[mask_7]
        closest_idx = (candidates["date"] - anchor).abs().idxmin()
        forecast = float(df.loc[closest_idx, "admissions"])
    else:
        # Try ±14 days
        mask_14 = date_diffs <= pd.Timedelta(days=14)
        if mask_14.any():
            candidates = df[mask_14]
            closest_idx = (candidates["date"] - anchor).abs().idxmin()
            forecast = float(df.loc[closest_idx, "admissions"])
        else:
            # Fallback: median of observations in the same month of the prior year
            target_month = target_end_date.month
            prior_year = target_end_date.year - 1

            month_mask = (df["date"].dt.month == target_month) & (
                df["date"].dt.year == prior_year
            )
            if month_mask.any():
                forecast = float(df.loc[month_mask, "admissions"].median())
            else:
                # Last resort: overall median
                forecast = float(df["admissions"].median()) if len(df) > 0 else 0.0

    # Clamp to nonnegative
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
