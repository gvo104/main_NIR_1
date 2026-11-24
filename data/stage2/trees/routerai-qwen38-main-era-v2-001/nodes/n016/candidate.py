"""Improved seasonal-analog forecast with multi-year blending and focused trend.

Key improvements over parent:
1. Sharper analog window decay (sigma=8 days vs 14) for more focused estimates
   that better capture the specific week's characteristics within the season.
2. Multi-year seasonal analog blending (70/30 weighted mean of 52w and 104w)
   for more robust seasonal estimates when longer history is available.
3. Recent-only trend adjustment using only the last 8 weeks of YoY ratios,
   avoiding contamination from older, potentially biased ratios in the parent.
4. Weighted geometric mean for trend factor (appropriate for multiplicative
   adjustment) with clip range [0.8, 1.2].
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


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

    if gap_weeks <= 2.0:
        # Short gap: exponential smoothing on recent observations
        alpha = 0.4
        level = values[-1]
        for i in range(n - 1, max(n - 8, -1), -1):
            level = alpha * values[i] + (1 - alpha) * level
        prediction = level
    else:
        # Large gap: seasonal analog with trend adjustment
        window_days = 21  # ±3 weeks
        sigma = 8.0  # sharper decay for focused estimate

        # Compute 52-week analog
        target_52w = target_end_date - pd.Timedelta(weeks=52)
        mask_52 = (dates >= target_52w - pd.Timedelta(days=window_days)) & (
            dates <= target_52w + pd.Timedelta(days=window_days)
        )

        analog_52 = None
        if mask_52.sum() >= 1:
            timedeltas = dates[mask_52] - target_52w
            distances = np.abs(timedeltas.days).astype(float)
            weights = np.exp(-distances / sigma)
            analog_52 = np.average(values[mask_52], weights=weights)

        # Compute 104-week analog if available
        analog_104 = None
        target_104w = target_end_date - pd.Timedelta(weeks=104)
        mask_104 = (dates >= target_104w - pd.Timedelta(days=window_days)) & (
            dates <= target_104w + pd.Timedelta(days=window_days)
        )
        if mask_104.sum() >= 1:
            timedeltas = dates[mask_104] - target_104w
            distances = np.abs(timedeltas.days).astype(float)
            weights = np.exp(-distances / sigma)
            analog_104 = np.average(values[mask_104], weights=weights)

        # Blend analogs with recency weighting
        if analog_52 is not None and analog_104 is not None:
            seasonal_estimate = 0.7 * analog_52 + 0.3 * analog_104
        elif analog_52 is not None:
            seasonal_estimate = analog_52
        elif analog_104 is not None:
            seasonal_estimate = analog_104
        else:
            seasonal_estimate = None

        if seasonal_estimate is not None:
            # Trend adjustment using only recent ratios (last 8 weeks)
            ratios = []
            ratio_weights = []

            recent_start = max(0, n - 8)
            for i in range(recent_start, n):
                obs_date = dates[i]
                prior_target = obs_date - pd.Timedelta(weeks=52)
                prior_mask = (dates >= prior_target - pd.Timedelta(days=10)) & (
                    dates <= prior_target + pd.Timedelta(days=10)
                )
                if prior_mask.sum() >= 1:
                    prior_val = values[prior_mask].mean()
                    if prior_val > 100 and values[i] > 100:
                        ratio = values[i] / prior_val
                        ratios.append(ratio)
                        recency_w = 0.7 ** (n - 1 - i)
                        ratio_weights.append(recency_w)

            if len(ratios) >= 3:
                log_ratios = np.log(np.array(ratios))
                ratio_weights_arr = np.array(ratio_weights)
                total_rw = ratio_weights_arr.sum()
                if total_rw > 0:
                    weighted_log_ratio = np.average(
                        log_ratios, weights=ratio_weights_arr
                    )
                    trend_factor = float(np.exp(weighted_log_ratio))
                    trend_factor = float(np.clip(trend_factor, 0.8, 1.2))
                    prediction = seasonal_estimate * trend_factor
                else:
                    prediction = seasonal_estimate
            else:
                prediction = seasonal_estimate
        else:
            # No seasonal analog; fall back to recent level
            prediction = values[-1]

    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": round(prediction, 2)}) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
