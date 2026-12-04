

```python
"""Improved seasonal forecasting with robust multi-week ratio estimation.

Key improvements over parent:
1. Robust ratio estimation: uses ALL matching flu-season weeks with magnitude
   filtering (both values > 200) and exponential recency weighting, giving
   a more stable and representative intensity ratio than the parent's last-8
   approach
2. Phase-aware seasonal window: shifts the reference window by 1 week based
   on the expected seasonal phase at the target date (buildup shifts forward,
   decline shifts backward)
3. Outlier-aware year weighting: down-weight years whose adjusted estimate
   deviates significantly from the median (MAD-based, z > 2.5)
4. Extended gap handling: for gaps 35-90 days, use a gradual transition from
   recent to seasonal; for gaps >90 days, rely entirely on seasonal
5. Wider ratio clipping [0.2, 4.0] to accommodate extreme seasonal intensity
"""

import csv
import json
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np


def main():
    with open("input/history.csv", newline="", encoding="utf-8") as f:
        history = list(csv.DictReader(f))

    with open("input/task.json", encoding="utf-8") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    dates = [datetime.strptime(r["date"], "%Y-%m-%d") for r in history]
    vals = np.array([float(r["admissions"]) for r in history])
    n = len(vals)

    last_date = dates[-1]
    gap_days = (target_end_date - last_date).days

    def find_closest(target_date, max_gap=14):
        diffs = np.array([(d - target_date).days for d in dates])
        abs_diffs = np.abs(diffs)
        idx = int(np.argmin(abs_diffs))
        if abs_diffs[idx] <= max_gap:
            return idx
        return None

    # --- Robust ratio estimation using all matching flu-season weeks ---
    def estimate_ratio_robust(k):
        """Estimate YoY ratio using all available matching weeks in the flu season.
        Requires both current and reference values to exceed 200 to ensure
        we're comparing meaningful seasonal activity, not background noise."""
        ratios = []
        weights = []
        for i, (d, v) in enumerate(zip(dates, vals)):
            woy = d.isocalendar()[1]
            in_season = (woy >= 35) or (woy <= 10)
            if not in_season or float(v) < 200:
                continue
            ref_date = d - timedelta(days=364 * k)
            idx_ref = find_closest(ref_date, max_gap=10)
            if idx_ref is not None and float(vals[idx_ref]) > 200:
                r = float(v) / float(vals[idx_ref])
                ratios.append(r)
                weights.append(0.85 ** (n - 1 - i))
        if len(ratios) >= 2:
            w = np.array(weights)
            w = w / w.sum()
            ratio = float(np.average(ratios, weights=w))
            return float(np.clip(ratio, 0.2, 4.0))
        elif len(ratios) == 1:
            return float(np.clip(ratios[0], 0.2, 4.0))
        return None

    # --- Expected phase shift at target date (based on week-of-year) ---
    def expected_phase_shift(td):
        woy = td.isocalendar()[1]
        if 35 <= woy <= 42:
            return 7   # Buildup phase: shift forward
        elif 2 <= woy <= 10:
            return -7  # Decline phase: shift backward
        return 0       # Peak or off-season: no shift

    phase_shift = expected_phase_shift(target_end_date)

    # --- Build seasonal estimates from multiple years ---
    estimates = []
    est_weights = []

    for k in range(1, 5):
        target_k = target_end_date - timedelta(days=364 * k)
        offsets = [-14, -7, 0, 7, 14]
        offsets = [o + phase_shift for o in offsets]

        window_vals = []
        window_weights = []
        for off in offsets:
            t = target_k + timedelta(days=off)
            idx = find_closest(t, max_gap=10)
            if idx is not None:
                window_vals.append(float(vals[idx]))
                window_weights.append(np.exp(-((off / 14.0) ** 2)))

        if not window_vals:
            continue

        w = np.array(window_weights)
        w = w / w.sum()
        seasonal_ref = float(np.dot(w, window_vals))

        # Apply robust ratio
        ratio_k = estimate_ratio_robust(k)
        if ratio_k is not None:
            est = seasonal_ref * ratio_k
        else:
            est = seasonal_ref

        estimates.append(est)
        est_weights.append(0.55 ** (k - 1))

    # --- Outlier-aware year weighting (MAD-based) ---
    if len(estimates) >= 3:
        est_arr = np.array(estimates)
        med = np.median(est_arr)
        mad = np.median(np.abs(est_arr - med))
        if mad > 0:
            for j in range(len(estimates)):
                z = abs(estimates[j] - med) / (1.4826 * mad)
                if z > 2.5:
                    est_weights[j] *= 0.3

    # --- Combine seasonal estimates ---
    if estimates:
        w = np.array(est_weights)
        w = w / w.sum()
        seasonal_pred = float(np.dot(w, estimates))
    else:
        seasonal_pred = None

    # --- Recent estimates ---
    n_recent = min(4, n)
    recent_vals = vals[-n_recent:]
    recent_dates = dates[-n_recent:]

    ew_w = np.array([0.72 ** i for i in range(n_recent)])
    ew_w = ew_w / ew_w.sum()
    recent_ew = float(np.dot(ew_w, recent_vals))

    if n_recent >= 3:
        x = np.array([(d - last_date).days for d in recent_dates], dtype=float)
        if np.ptp(x) > 0:
            coeffs = np.polyfit(x, recent_vals.astype(float), 1)
            recent_trend = max(0.0, float(np.polyval(coeffs, gap_days)))
        else:
            recent_trend = float(recent_vals[-1])
    else:
        recent_trend = float(recent_vals[-1])

    if gap_days <= 14:
        recent_val = 0.4 * recent_trend + 0.6 * recent_ew
    elif gap_days <= 28:
        recent_val = 0.2 * recent_trend + 0.8 * recent_ew
    else:
        recent_val = recent_ew

    # --- Final blend ---
    if seasonal_pred is None:
        pred = recent_val
    elif gap_days <= 7:
        pred = recent_val
    elif gap_days <= 35:
        t = np.clip((gap_days - 7) / 28.0, 0.0, 1.0)
        w_recent = 1.0 - t * t * (3.0 - 2.0 * t)
        pred = w_recent * recent_val + (1.0 - w_recent) * seasonal_pred
    elif gap_days <= 90:
        t = np.clip((gap_days - 35) / 55.0, 0.0, 1.0)
        w_recent = (1.0 - t) * 0.15
        pred = w_recent * recent_val + (1.0 - w_recent) * seasonal_pred
    else:
        pred = seasonal_pred

    # Safety
    if not np.isfinite(pred) or pred < 0:
        pred = max(0.0, float(np.median(vals)))

    Path("working").mkdir(parents=True, exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": float(pred)}) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
```