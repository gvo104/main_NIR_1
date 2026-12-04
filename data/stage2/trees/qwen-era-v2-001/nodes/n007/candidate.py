"""Improved seasonal forecast with Gaussian kernel, 3-year blending, and recency adjustment.

Improvements over parent:
1. Gaussian kernel (sigma=7 days) replaces inverse-distance weighting for smoother seasonal matching
2. Extends blending to 3 years when data is available (weights 0.55/0.30/0.15)
3. Blends with recent observations when the data gap to target is small (<=21 days),
   exploiting high week-to-week autocorrelation in flu admissions
"""

import json
import csv
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np


def load_inputs():
    with Path("input/history.csv").open(newline="", encoding="utf-8") as f:
        history = list(csv.DictReader(f))
    with Path("input/task.json").open(encoding="utf-8") as f:
        task = json.load(f)
    return history, task


def gaussian_seasonal(
    target_date, dates_np, admissions, lag_days, sigma=7.0, max_days=28
):
    """Gaussian-kernel weighted average centered on the seasonal analog date."""
    seasonal_target = np.datetime64(target_date - timedelta(days=lag_days))
    diffs = np.abs(dates_np - seasonal_target).astype(np.int64).astype(float)
    mask = diffs <= max_days
    if not mask.any():
        return None
    weights = np.exp(-0.5 * (diffs[mask] / sigma) ** 2)
    wsum = weights.sum()
    if wsum < 1e-10:
        return None
    return float(np.dot(admissions[mask], weights) / wsum)


def main():
    history, task = load_inputs()
    if not history:
        raise ValueError("history is empty")

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    dates = [datetime.strptime(r["date"], "%Y-%m-%d") for r in history]
    admissions = np.array([float(r["admissions"]) for r in history])
    dates_np = np.array(dates, dtype="datetime64[D]")

    sigma = 7.0
    max_days = 28

    # Compute seasonal forecasts for each year lag
    pred_1yr = gaussian_seasonal(
        target_end_date, dates_np, admissions, 364, sigma, max_days
    )
    pred_2yr = gaussian_seasonal(
        target_end_date, dates_np, admissions, 728, sigma, max_days
    )
    pred_3yr = gaussian_seasonal(
        target_end_date, dates_np, admissions, 1092, sigma, max_days
    )

    # Multi-year blend with recency weighting
    preds = []
    weights = []
    if pred_1yr is not None:
        preds.append(pred_1yr)
        weights.append(0.55)
    if pred_2yr is not None:
        preds.append(pred_2yr)
        weights.append(0.30)
    if pred_3yr is not None:
        preds.append(pred_3yr)
        weights.append(0.15)

    if preds:
        wsum = sum(weights)
        seasonal_pred = sum(p * w for p, w in zip(preds, weights)) / wsum
    else:
        seasonal_pred = None

    # Gap-based blending with recent observations
    gap_days = max(0, (target_end_date - dates[-1]).days)

    if seasonal_pred is not None:
        if gap_days <= 7:
            # Last observation is the previous week; high autocorrelation
            recent = float(admissions[-1])
            prediction = 0.5 * seasonal_pred + 0.5 * recent
        elif gap_days <= 21:
            # Recent data still informative
            recent = float(np.mean(admissions[-3:]))
            prediction = 0.7 * seasonal_pred + 0.3 * recent
        else:
            # Rely on seasonal forecast
            prediction = seasonal_pred
    else:
        # Fallback when no seasonal analog is available
        if gap_days <= 14:
            prediction = float(admissions[-1])
        else:
            n = min(8, len(admissions))
            prediction = float(np.mean(admissions[-n:]))

    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": prediction}) + "\n", encoding="utf-8"
    )


main()
