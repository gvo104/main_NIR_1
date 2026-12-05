

```python
"""Local seasonal trajectory projection at anchor date for influenza forecasting.
Fits a linear trend to observations within +/-28 days of the 52-week-prior anchor
date, projects to the exact anchor date to capture seasonal phase (rising/peaking/falling),
and blends with persistence using a gap-dependent weight. No ratio scaling or
cross-season trend is used, per planner direction n027-d001.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    history = history.sort_values("date").reset_index(drop=True)

    last_obs_date = history["date"].iloc[-1]
    last_obs_val = float(history["admissions"].iloc[-1])
    gap_days = (target_end - last_obs_date).days

    # Seasonal anchor: 52 weeks before target
    anchor_date = target_end - pd.Timedelta(weeks=52)

    # Compute days from anchor for all observations
    days_from_anchor = (history["date"] - anchor_date).dt.total_seconds() / 86400.0

    # Select observations within +/-28 days of anchor
    mask_28 = days_from_anchor.abs() <= 28.0
    if mask_28.sum() >= 3:
        x = days_from_anchor[mask_28].values
        y = history["admissions"][mask_28].values.astype(float)
    else:
        # Expand to +/-42 days
        mask_42 = days_from_anchor.abs() <= 42.0
        if mask_42.sum() >= 3:
            x = days_from_anchor[mask_42].values
            y = history["admissions"][mask_42].values.astype(float)
        else:
            # Fall back to single closest observation
            idx = days_from_anchor.abs().idxmin()
            seasonal_forecast = max(0.0, float(history["admissions"].loc[idx]))
            w = min(1.0, gap_days / 21.0)
            forecast_val = (1.0 - w) * last_obs_val + w * seasonal_forecast
            return max(0.0, forecast_val)

    # Fit linear regression (degree 1) and predict at days=0 (anchor date)
    coeffs = np.polyfit(x, y, 1)
    seasonal_forecast = float(np.polyval(coeffs, 0.0))
    seasonal_forecast = max(0.0, seasonal_forecast)

    # Gap-dependent blend: small gap -> persistence, large gap -> seasonal
    w = min(1.0, gap_days / 21.0)
    forecast_val = (1.0 - w) * last_obs_val + w * seasonal_forecast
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