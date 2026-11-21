"""Improved seasonal forecast with ISO-week alignment, multi-year exponential blending,
and multiplicative level adjustment for weekly US influenza hospital admissions.

Improvements over parent:
1. ISO calendar week alignment instead of fixed 364-day lag (more precise seasonal matching)
2. Uses up to 3 prior years with exponential recency weighting (0.5^(lag-1))
3. Multiplicative level adjustment comparing recent observations to the same calendar
   period in the prior year, accounting for year-over-year intensity changes
4. More robust fallback chain
"""

import json
import csv
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd


def load_inputs():
    with Path("input/history.csv").open(newline="", encoding="utf-8") as f:
        history = list(csv.DictReader(f))
    with Path("input/task.json").open(encoding="utf-8") as f:
        task = json.load(f)
    return history, task


def main():
    history, task = load_inputs()
    if not history:
        raise ValueError("history is empty")

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    dates = [datetime.strptime(r["date"], "%Y-%m-%d") for r in history]
    admissions = [float(r["admissions"]) for r in history]

    df = pd.DataFrame({"date": dates, "admissions": admissions})
    iso = df["date"].dt.isocalendar()
    df["iso_year"] = iso["year"].astype(int)
    df["iso_week"] = iso["week"].astype(int)

    target_iso_year = target_end_date.isocalendar()[0]
    target_iso_week = target_end_date.isocalendar()[1]

    # Step 1: Seasonal forecasts from prior years using ISO week alignment
    seasonal_preds = []
    for lag in range(1, 4):
        prior_year = target_iso_year - lag
        # Find observations in prior ISO year with week within +/-2 of target week
        lo_week = max(1, target_iso_week - 2)
        hi_week = min(53, target_iso_week + 2)
        mask = (df["iso_year"] == prior_year) & (
            (df["iso_week"] >= lo_week) & (df["iso_week"] <= hi_week)
        )
        if mask.any():
            subset = df[mask]
            week_diff = np.abs(
                subset["iso_week"].values.astype(float) - target_iso_week
            )
            weights = 1.0 / (1.0 + week_diff)
            pred = float(np.average(subset["admissions"].values, weights=weights))
            seasonal_preds.append((lag, pred))
        else:
            # Try expanding window to +/-4 weeks for sparse data
            lo_week2 = max(1, target_iso_week - 4)
            hi_week2 = min(53, target_iso_week + 4)
            mask2 = (df["iso_year"] == prior_year) & (
                (df["iso_week"] >= lo_week2) & (df["iso_week"] <= hi_week2)
            )
            if mask2.any():
                subset = df[mask2]
                week_diff = np.abs(
                    subset["iso_week"].values.astype(float) - target_iso_week
                )
                weights = 1.0 / (1.0 + week_diff)
                pred = float(np.average(subset["admissions"].values, weights=weights))
                seasonal_preds.append((lag, pred))

    if not seasonal_preds:
        # Fallback: last observation
        prediction = max(0.0, admissions[-1])
    else:
        # Exponential recency weighting: more recent years get more weight
        lags = [lag for lag, _ in seasonal_preds]
        preds = [pred for _, pred in seasonal_preds]
        weights = [0.5 ** (lag - 1) for lag in lags]
        base_pred = float(np.average(preds, weights=weights))

        # Step 2: Multiplicative level adjustment
        # Compare last 8 weeks to same ISO weeks in the prior year
        n_recent = min(8, len(df))
        recent = df.iloc[-n_recent:].copy()

        # Determine the prior year for adjustment based on most recent data
        recent_year = int(recent["iso_year"].iloc[-1])
        prior_adj_year = recent_year - 1

        adj_ratios = []
        for _, row in recent.iterrows():
            rw = int(row["iso_week"])
            adj_mask = (df["iso_year"] == prior_adj_year) & (df["iso_week"] == rw)
            if adj_mask.any():
                prior_val = float(df.loc[adj_mask, "admissions"].iloc[0])
                cur_val = float(row["admissions"])
                if prior_val > 50:  # avoid instability near zero
                    adj_ratios.append(cur_val / prior_val)

        if adj_ratios:
            level_ratio = float(np.median(adj_ratios))
            level_ratio = float(np.clip(level_ratio, 0.5, 2.0))
            prediction = base_pred * level_ratio
        else:
            prediction = base_pred

    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": prediction}) + "\n", encoding="utf-8"
    )


main()
