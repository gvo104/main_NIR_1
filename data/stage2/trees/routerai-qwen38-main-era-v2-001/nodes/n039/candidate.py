"""Fixed seasonal analog forecasting with confidence-weighted multi-year blending.

Fixes the parent's TypeError by ensuring all date arithmetic uses np.datetime64
consistently rather than mixing pd.Timestamp with numpy datetime64 arrays.
Preserves the original modelling approach: short-gap exponential smoothing
blended with seasonal analogs, and large-gap multi-year analog weighting with
damped YoY ratio adjustment.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def seasonal_analog(
    dates, values, target_date, weeks_back, window_days=35, half_life=12.0
):
    """Find weighted seasonal analog value at `weeks_back` weeks before target_date.

    Returns (value, confidence) or None if no data found.
    """
    # Convert target_date to np.datetime64 to avoid TypeError with numpy arrays
    target_np = np.datetime64(target_date)
    analog_date = target_np - np.timedelta64(weeks_back * 7, "D")
    window_td = np.timedelta64(window_days, "D")

    mask = (dates >= analog_date - window_td) & (dates <= analog_date + window_td)

    if not mask.any():
        return None

    dist_days = np.abs(dates[mask] - analog_date).astype("timedelta64[D]").astype(float)
    weights = np.power(0.5, dist_days / half_life)
    total_weight = weights.sum()

    if total_weight == 0:
        return None

    val = float(np.dot(values[mask], weights) / total_weight)
    # Confidence: 1.0 for exact match, decays with distance to nearest obs
    conf = float(np.power(0.5, dist_days.min() / 14.0))
    return (val, conf)


def yoy_ratio(dates, values, n_pairs=8):
    """Estimate median year-over-year ratio from recent overlapping data."""
    n = len(values)
    if n < 56:
        return 1.0

    ratios = []
    start = max(n - n_pairs, 52)
    for i in range(start, n):
        target_52 = dates[i] - np.timedelta64(364, "D")
        window_td = np.timedelta64(21, "D")
        mask = (dates >= target_52 - window_td) & (dates <= target_52 + window_td)
        # Exclude self
        if i < len(dates):
            mask = mask.copy()
            mask[i] = False
        if mask.any():
            dist = (
                np.abs(dates[mask] - target_52).astype("timedelta64[D]").astype(float)
            )
            w = np.power(0.5, dist / 7.0)
            tw = w.sum()
            if tw > 0:
                analog_val = float(np.dot(values[mask], w) / tw)
                if analog_val > 20:
                    ratios.append(values[i] / analog_val)

    if len(ratios) < 3:
        return 1.0

    return float(np.clip(np.median(ratios), 0.6, 1.5))


def main():
    history = pd.read_csv("input/history.csv", parse_dates=["date"])
    task = json.loads(Path("input/task.json").read_text())
    target_end_date = pd.Timestamp(task["target_end_date"])

    history = history.sort_values("date").reset_index(drop=True)
    dates = history["date"].to_numpy(dtype="datetime64[ns]")
    values = history["admissions"].values.astype(float)
    n = len(values)

    last_date = pd.Timestamp(dates[-1])
    gap_days = int((target_end_date - last_date).days)
    gap_weeks = gap_days / 7.0

    if gap_weeks <= 3.0:
        # Short gap: recent data dominates
        n_recent = min(10, n)
        recent_vals = values[-n_recent:]
        # Weights: 0.55^k where k=0 is most recent
        rec_weights = np.power(0.55, np.arange(n_recent - 1, -1, -1))
        rec_weights /= rec_weights.sum()
        recent_pred = float(np.dot(recent_vals, rec_weights))

        # Seasonal analog for blending
        sa = seasonal_analog(dates, values, target_end_date, 52)
        if sa is not None and sa[1] > 0.3:
            # Blend weight on recent: higher for shorter gaps
            w_recent = (
                0.80 if gap_weeks <= 1.0 else (0.70 if gap_weeks <= 2.0 else 0.60)
            )
            prediction = w_recent * recent_pred + (1.0 - w_recent) * sa[0]
        else:
            prediction = recent_pred
    else:
        # Large gap: seasonal analog with confidence weighting
        sa_52 = seasonal_analog(dates, values, target_end_date, 52)
        sa_104 = seasonal_analog(dates, values, target_end_date, 104)
        sa_156 = seasonal_analog(dates, values, target_end_date, 156)

        # Mild YoY adjustment (damped to 25% of the ratio deviation)
        yoy = yoy_ratio(dates, values, n_pairs=8)
        damp = 1.0 + 0.25 * (yoy - 1.0)

        candidates = []
        if sa_52 is not None:
            candidates.append((sa_52[0] * damp, 0.55 * sa_52[1]))
        if sa_104 is not None:
            candidates.append((sa_104[0] * damp, 0.30 * sa_104[1]))
        if sa_156 is not None:
            candidates.append((sa_156[0] * damp, 0.15 * sa_156[1]))

        if candidates:
            total_w = sum(w for _, w in candidates)
            if total_w > 0:
                prediction = sum(v * w for v, w in candidates) / total_w
            else:
                prediction = float(values[-1])
        else:
            prediction = float(values[-1])

    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": round(prediction, 2)}) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
