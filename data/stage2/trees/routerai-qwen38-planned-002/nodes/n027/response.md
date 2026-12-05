

```python
"""Year-over-year level ratio scaling of seasonal anchor for influenza forecasting.
Extends the parent's last-year-same-time lookup by estimating a ratio of current-season
level to same-period last-year level from the most recent K=6 observations and their
52-week-prior matches. The seasonal anchor is scaled by this ratio to correct for
year-to-year intensity shifts. Blends with persistence using gap-dependent weight and
adds a short-term trend adjustment.
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    history = history.sort_values("date").reset_index(drop=True)

    last_obs_date = history["date"].iloc[-1]
    last_obs_val = float(history["admissions"].iloc[-1])
    gap_days = (target_end - last_obs_date).days

    # Seasonal anchor: 52 weeks before target
    anchor_date = target_end - pd.Timedelta(weeks=52)
    diffs = (history["date"] - anchor_date).abs()
    idx = diffs.idxmin()
    last_year_val = float(history["admissions"].loc[idx])
    anchor_dist_days = float(diffs.loc[idx].days)

    if anchor_dist_days <= 28:
        seasonal_forecast = last_year_val
    else:
        seasonal_forecast = last_obs_val

    # Estimate level ratio from last K=6 observations vs their 52-week-prior matches
    K = 6
    start = max(0, len(history) - K)
    recent_vals = []
    prior_vals = []

    for i in range(start, len(history)):
        obs_date = history["date"].iloc[i]
        obs_val = float(history["admissions"].iloc[i])
        prior_date = obs_date - pd.Timedelta(weeks=52)

        prior_diffs = (history["date"] - prior_date).abs()
        prior_idx = prior_diffs.idxmin()
        prior_dist = float(prior_diffs.loc[prior_idx].days)

        if prior_dist <= 21:
            recent_vals.append(obs_val)
            prior_vals.append(float(history["admissions"].loc[prior_idx]))

    if len(recent_vals) >= 3:
        mean_recent = float(np.mean(recent_vals))
        mean_prior = float(np.mean(prior_vals))
        if mean_prior > 1.0:
            ratio = mean_recent / mean_prior
            ratio = float(np.clip(ratio, 0.4, 2.5))
        else:
            ratio = 1.0
    else:
        ratio = 1.0

    adjusted_seasonal = seasonal_forecast * ratio

    # Gap-dependent blend: small gap -> persistence, large gap -> seasonal
    w = min(1.0, gap_days / 28.0)
    forecast_val = (1.0 - w) * last_obs_val + w * adjusted_seasonal

    # Trend adjustment: last 4 vs preceding 4
    if len(history) >= 8:
        last4 = history["admissions"].iloc[-4:]
        prev4 = history["admissions"].iloc[-8:-4]
        slope = float(last4.mean() - prev4.mean())
        if abs(slope) > 0.10 * last_obs_val:
            trend_adj = w * slope * (gap_days / 7.0) * 0.5
            forecast_val += trend_adj

    forecast_val = max(0.0, forecast_val)
    return forecast_val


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