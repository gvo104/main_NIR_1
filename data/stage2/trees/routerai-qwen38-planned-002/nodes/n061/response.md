

```python
"""Seasonal ratio with current-level estimation for gap-robust influenza forecasting.
Replaces the parent's absolute last-year anchor with a seasonal ratio (target-week
value / that year's annual mean) applied to an independently estimated current level.
This corrects for interannual level shifts in flu admissions that the parent's
absolute anchor cannot capture. Falls back to the parent's calendar-closest anchor
when no same-week observation exists. A confidence blend based on the observation
gap combines the ratio forecast with the anchor forecast.
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np

NS_PER_DAY = 86400000000000


def forecast(history, task):
    target_ts = pd.Timestamp(task["target_end_date"])
    target_day = int(target_ts.value) // NS_PER_DAY
    target_iso_week = int(target_ts.isocalendar().week)

    history = history.sort_values("date").reset_index(drop=True)
    history["day"] = history["date"].values.astype(np.int64) // NS_PER_DAY
    history["iso_week"] = [int(x.isocalendar().week) for x in history["date"]]
    history["iso_year"] = [int(x.isocalendar().year) for x in history["date"]]

    last_obs_day = int(history["day"].iloc[-1])
    last_obs_val = float(history["admissions"].iloc[-1])
    gap_days = target_day - last_obs_day

    # Annual means per ISO year
    annual_means = history.groupby("iso_year")["admissions"].mean()

    # Seasonal ratios from same-ISO-week observations
    same_week_mask = history["iso_week"] == target_iso_week
    same_week_obs = history[same_week_mask]

    ratios = []
    for _, row in same_week_obs.iterrows():
        am = float(annual_means.loc[row["iso_year"]])
        if am > 0:
            ratios.append(float(row["admissions"]) / am)

    # Current level estimate
    n_recent = min(13, len(history))
    recent_level = float(history["admissions"].iloc[-n_recent:].mean())

    if gap_days > 70 and len(history) >= 4:
        last4_mean = float(history["admissions"].iloc[-4:].mean())
        if last4_mean > 0 and recent_level > 0:
            current_level = float(np.sqrt(recent_level * last4_mean))
        else:
            current_level = recent_level
    else:
        current_level = recent_level

    # Parent-style anchor: calendar-closest to target - 364 days
    anchor_day = target_day - 364
    diffs = (history["day"] - anchor_day).abs()
    idx = diffs.idxmin()
    last_year_val = float(history["admissions"].loc[idx])
    anchor_dist_days = int(diffs.loc[idx])

    if anchor_dist_days <= 28:
        anchor_forecast = last_year_val
    else:
        anchor_forecast = last_obs_val

    # Ratio forecast
    if len(ratios) > 0:
        ratio_forecast = current_level * float(np.median(ratios))
    else:
        ratio_forecast = None

    # Confidence blend
    if ratio_forecast is not None:
        if gap_days > 60:
            forecast_val = 0.7 * ratio_forecast + 0.3 * anchor_forecast
        else:
            forecast_val = 0.5 * ratio_forecast + 0.5 * anchor_forecast
    else:
        # Full parent fallback with gap-dependent persistence blend
        w = min(1.0, gap_days / 28.0)
        forecast_val = (1.0 - w) * last_obs_val + w * anchor_forecast

    return max(0.0, float(forecast_val))


def main():
    history = pd.read_csv("input/history.csv", parse_dates=["date"])
    task = json.loads(Path("input/task.json").read_text())
    prediction = float(forecast(history, task))

    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": prediction}, allow_nan=False)
    )


if __name__ == "__main__":
    main()
```