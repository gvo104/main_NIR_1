"""Improved seasonal forecast with ratio-based level adjustment for weekly US influenza
hospital admissions.

Improvements over parent:
1. Extends seasonal analogs to 3 prior years (vs 2) with exponential decay weights
2. Wider matching window (14 days vs 10) for more robust seasonal estimates
3. When recent data is available (within 14 days of target), applies a damped
   seasonal-ratio adjustment that projects the current level forward using
   last year's seasonal shape between the two dates
4. Adaptive blending between the multi-year seasonal analog and the ratio-adjusted
   forecast, weighted by data recency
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


def seasonal_analog(target_date, dates_np, admissions, lag_days, window_days=14):
    """Return inverse-distance weighted average of observations near (target - lag_days)."""
    seasonal_target = np.datetime64(target_date - timedelta(days=lag_days))
    diffs = np.abs(dates_np - seasonal_target).astype(np.int64)
    mask = diffs <= window_days
    if not mask.any():
        return None
    weights = 1.0 / (diffs[mask].astype(float) + 1.0)
    return float(np.average(admissions[mask], weights=weights))


def main():
    history, task = load_inputs()
    if not history:
        raise ValueError("history is empty")

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    dates = [datetime.strptime(r["date"], "%Y-%m-%d") for r in history]
    admissions = np.array([float(r["admissions"]) for r in history])
    dates_np = np.array(dates, dtype="datetime64[D]")

    # --- 1. Multi-year seasonal forecast ---
    seasonal_preds = []
    seasonal_weights = []
    for lag, w in [(364, 1.0), (728, 0.55), (1092, 0.30)]:
        val = seasonal_analog(
            target_end_date, dates_np, admissions, lag, window_days=14
        )
        if val is not None:
            seasonal_preds.append(val)
            seasonal_weights.append(w)

    if seasonal_preds:
        seasonal_pred = float(np.average(seasonal_preds, weights=seasonal_weights))
    else:
        seasonal_pred = float(admissions[-1])

    # --- 2. Seasonal-ratio adjustment when data is recent ---
    last_date = dates_np[-1]
    lag_to_target = int((np.datetime64(target_end_date) - last_date).astype(np.int64))

    prediction = seasonal_pred

    if 0 <= lag_to_target <= 14:
        # Compute last year's ratio between last-obs date and target date
        ly_target = seasonal_analog(
            target_end_date, dates_np, admissions, 364, window_days=14
        )
        ly_last = seasonal_analog(dates[-1], dates_np, admissions, 364, window_days=14)

        if ly_target is not None and ly_last is not None and ly_last > 10.0:
            ratio = ly_target / ly_last
            # Damp the ratio to avoid over-amplification of noise
            damped_ratio = 1.0 + 0.7 * (ratio - 1.0)
            ratio_pred = float(admissions[-1] * damped_ratio)

            # Blend: more weight on ratio when data is fresher
            if lag_to_target <= 7:
                w_ratio = 0.45
            else:
                w_ratio = 0.30

            prediction = (1.0 - w_ratio) * seasonal_pred + w_ratio * ratio_pred

    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": prediction}) + "\n", encoding="utf-8"
    )


main()
