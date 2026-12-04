

```python
"""
Improved influenza admission forecast with dual-trend seasonal analog
and exponential smoothing ensemble.

Improvements over parent (MAE 12013.656):
1. Wider seasonal analog window (±42 days, σ=20) with 3-year analog pool
   to better accommodate inter-annual peak timing shifts of 1-3 weeks.
2. Dual trend estimation: peak-to-peak ratio (robust, low-noise) blended
   with same-period YoY ratios (phase-specific), using confidence-weighted
   combination and a softer clip [0.60, 1.50].
3. Ensemble with additive seasonal Holt-Winters exponential smoothing
   restricted to the most recent 2 years for model diversity.
4. Momentum-aware short-gap blend that adjusts the recent level by the
   direction of change over the last 3 weeks.
5. Upper-bound safety clip at 3× max observed to prevent extreme outliers.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def find_seasonal_peaks(dates, values, min_val=1200, window=3, min_gap_days=56):
    """Find indices of seasonal peaks (local maxima above threshold)."""
    n = len(values)
    peaks = []
    for i in range(window, n - window):
        if values[i] < min_val:
            continue
        local = values[i - window:i + window + 1]
        if values[i] == np.max(local):
            if peaks and (dates[i] - dates[peaks[-1]]).days < min_gap_days:
                if values[i] > values[peaks[-1]]:
                    peaks[-1] = i
                continue
            peaks.append(i)
    return peaks


def main():
    history = pd.read_csv("input/history.csv", parse_dates=["date"])
    task = json.loads(Path("input/task.json").read_text())
    target_end_date = pd.Timestamp(task["target_end_date"])

    history = history.sort_values("date").reset_index(drop=True)
    dates = pd.DatetimeIndex(history["date"])
    values = history["admissions"].values.astype(float)
    n = len(values)

    last_date = dates[-1]
    gap_days = int((target_end_date - last_date).days)
    gap_weeks = gap_days / 7.0

    # === Seasonal analog (multi-year, wide window) ===
    analog_estimates = []
    analog_weights = []

    for year_offset in [52, 104, 156]:
        target_prior = target_end_date - pd.Timedelta(weeks=year_offset)
        window_days = 42
        sigma = 20.0

        mask = (dates >= target_prior - pd.Timedelta(days=window_days)) & (
            dates <= target_prior + pd.Timedelta(days=window_days)
        )
        if mask.sum() >= 2:
            distances = np.abs((dates[mask] - target_prior).days)
            w = np.exp(-distances / sigma)
            estimate = float(np.average(values[mask], weights=w))
            year_w = 0.55 ** (year_offset // 52 - 1)
            analog_estimates.append(estimate)
            analog_weights.append(year_w)

    if analog_estimates:
        aw = np.array(analog_weights)
        ae = np.array(analog_estimates)
        base_seasonal = float(np.average(ae, weights=aw))
    else:
        base_seasonal = float(np.mean(values[-min(20, n):]))

    # === Dual trend estimation ===
    # Peak-based trend
    peak_indices = find_seasonal_peaks(dates, values)
    peak_ratio = 1.0
    peak_conf = 0.0
    if len(peak_indices) >= 2:
        rp = values[peak_indices[-1]]
        pp = values[peak_indices[-2]]
        if pp > 500 and rp > 500:
            peak_ratio = float(np.clip(rp / pp, 0.5, 2.0))
            peak_conf = 1.0

    # Same-period YoY ratio trend
    target_doy = target_end_date.dayofyear
    ratios = []
    ratio_weights = []
    for i in range(n):
        obs_doy = dates[i].dayofyear
        doy_diff = min(abs(obs_doy - target_doy), 365 - abs(obs_doy - target_doy))
        if doy_diff > 70:
            continue
        obs_date = dates[i]
        prior_target = obs_date - pd.Timedelta(weeks=52)
        prior_mask = (dates >= prior_target - pd.Timedelta(days=14)) & (
            dates <= prior_target + pd.Timedelta(days=14)
        )
        if prior_mask.sum() >= 1:
            prior_val = float(values[prior_mask].mean())
            if prior_val > 200 and values[i] > 200:
                ratio = values[i] / prior_val
                ratios.append(ratio)
                recency_w = 0.85 ** (n - 1 - i)
                ratio_weights.append(recency_w)

    ratio_trend = 1.0
    ratio_conf = 0.0
    if len(ratios) >= 3:
        ratios_arr = np.array(ratios)
        rw = np.array(ratio_weights)
        tw = float(rw.sum())
        if tw > 0:
            ratio_trend = float(np.clip(np.average(ratios_arr, weights=rw), 0.60, 1.60))
            ratio_conf = min(1.0, len(ratios) / 5.0)

    # Combine trends by confidence
    if peak_conf > 0 and ratio_conf > 0:
        tc = peak_conf + ratio_conf
        trend_factor = (peak_conf * peak_ratio + ratio_conf * ratio_trend) / tc
    elif peak_conf > 0:
        trend_factor = peak_ratio
    elif ratio_conf > 0:
        trend_factor = ratio_trend
    else:
        trend_factor = 1.0
    trend_factor = float(np.clip(trend_factor, 0.60, 1.50))

    method1 = base_seasonal * trend_factor

    # === Exponential smoothing ensemble member ===
    method_es = None
    if n >= 30 and gap_weeks > 2:
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing

            start = max(dates[0], target_end_date - pd.Timedelta(weeks=110))
            end = target_end_date - pd.Timedelta(weeks=1)
            full_range = pd.date_range(start, end, freq="7S")
            series = pd.Series(values, index=dates).reindex(full_range)
            series = series.ffill().bfill()
            if len(series) >= 30:
                model = ExponentialSmoothing(
                    series,
                    trend="add",
                    seasonal="add",
                    seasonal_periods=52,
                    initialization_method="estimated",
                )
                fitted = model.fit(optimized=True)
                fc = fitted.forecast(1)
                method_es = float(fc.iloc[0])
                if not np.isfinite(method_es) or method_es < 0:
                    method_es = None
        except Exception:
            method_es = None

    # === Combine ===
    if method_es is not None:
        if gap_weeks > 10:
            es_w = 0.20
        elif gap_weeks > 5:
            es_w = 0.30
        else:
            es_w = 0.40
        prediction = (1.0 - es_w) * method1 + es_w * method_es
    else:
        prediction = method1

    # === Short-gap momentum blend ===
    if 0 < gap_weeks <= 3:
        alpha = 0.4
        level = values[-1]
        for i in range(n - 1, max(n - 6, -1), -1):
            level = alpha * values[i] + (1.0 - alpha) * level
        if n >= 3:
            recent_change = (values[-1] - values[-3]) / max(values[-3], 1.0)
            momentum = float(np.clip(recent_change, -0.3, 0.3))
            level *= (1.0 + momentum * 0.5)
        blend_w = min(0.5, 0.15 + gap_weeks * 0.1)
        prediction = (1.0 - blend_w) * prediction + blend_w * level

    # === Safety ===
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(np.mean(values[-min(10, n):]))
    prediction = min(prediction, float(np.max(values)) * 3.0)
    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": round(prediction, 2)}) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
```