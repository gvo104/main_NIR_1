

```python
"""Multi-year seasonal analog with signal-quality-weighted trend adjustment.

Improvements over parent:
1. Wider analog window (±28 days) with sharper exponential decay (sigma=7)
   to capture more context while maintaining focus on the exact seasonal position.
2. Multi-year analog blending (up to 4 years) with geometric recency weighting
   instead of fixed 70/30 blend, adapting to available history length.
3. Signal-quality-weighted trend estimation over 12 weeks: ratios where both
   current and prior-year values are low (off-season noise) are down-weighted,
   reducing bias in the trend factor.
4. Slightly wider trend clip [0.75, 1.25] to accommodate larger year-over-year
   amplitude changes in severe flu seasons.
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
        for i in range(n - 1, max(n - 10, -1), -1):
            level = alpha * values[i] + (1 - alpha) * level
        prediction = level
    else:
        # Large gap: multi-year seasonal analog with trend adjustment
        window_days = 28  # ±4 weeks
        sigma = 7.0  # sharp decay for focused estimate

        # Compute analogs for multiple years with recency weighting
        year_recency_weights = []
        analog_values = []

        for year_offset in [52, 104, 156, 208]:
            target_year = target_end_date - pd.Timedelta(weeks=year_offset)
            mask = (
                (dates >= target_year - pd.Timedelta(days=window_days))
                & (dates <= target_year + pd.Timedelta(days=window_days))
            )

            if mask.sum() >= 1:
                timedeltas = dates[mask] - target_year
                distances = np.abs(timedeltas.days).astype(float)
                weights = np.exp(-distances / sigma)
                analog = float(np.average(values[mask], weights=weights))

                # Geometric recency: most recent year gets weight 1.0
                recency_w = 0.6 ** (year_offset / 52.0 - 1.0)
                year_recency_weights.append(recency_w)
                analog_values.append(analog)

        if analog_values:
            total_w = sum(year_recency_weights)
            seasonal_estimate = sum(
                w * a for w, a in zip(year_recency_weights, analog_values)
            ) / total_w
        else:
            seasonal_estimate = None

        if seasonal_estimate is not None:
            # Trend adjustment using YoY ratios with signal-quality weighting
            ratios = []
            ratio_weights = []

            recent_start = max(0, n - 12)
            for i in range(recent_start, n):
                obs_date = dates[i]
                prior_target = obs_date - pd.Timedelta(weeks=52)
                prior_mask = (
                    (dates >= prior_target - pd.Timedelta(days=14))
                    & (dates <= prior_target + pd.Timedelta(days=14))
                )
                if prior_mask.sum() >= 1:
                    prior_val = float(values[prior_mask].mean())
                    if prior_val > 500 and values[i] > 500:
                        ratio = values[i] / prior_val
                        ratios.append(ratio)
                        # Recency weight (slower decay than parent for more history)
                        recency_w = 0.85 ** (n - 1 - i)
                        # Signal quality: down-weight when both values are low
                        signal_w = min(values[i], prior_val) / 5000.0
                        signal_w = min(signal_w, 1.0)
                        ratio_weights.append(recency_w * signal_w)

            if len(ratios) >= 3:
                log_ratios = np.log(np.array(ratios))
                ratio_weights_arr = np.array(ratio_weights)
                total_rw = ratio_weights_arr.sum()
                if total_rw > 0:
                    weighted_log_ratio = float(
                        np.average(log_ratios, weights=ratio_weights_arr)
                    )
                    trend_factor = float(np.exp(weighted_log_ratio))
                    trend_factor = float(np.clip(trend_factor, 0.75, 1.25))
                    prediction = seasonal_estimate * trend_factor
                else:
                    prediction = seasonal_estimate
            else:
                prediction = seasonal_estimate
        else:
            # No seasonal analog available; fall back to recent level
            prediction = values[-1]

    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": round(prediction, 2)}) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
```