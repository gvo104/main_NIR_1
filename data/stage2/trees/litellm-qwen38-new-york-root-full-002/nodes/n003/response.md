

```python
"""
SARIMA with Annual Seasonality (s=52) for NY influenza hospital admissions.

Mechanism: Fit SARIMA(p,0,q)(P,0,Q,52) models via grid search (p,q,P,Q in {0,1}),
select by AIC, and forecast h steps ahead where h = round((target_end_date -
last_obs_date).days / 7). The seasonal component (period 52) captures the
recurring annual shape of influenza admissions, enabling projection into future
seasons even when recent data is stale (long-lag origins).

Fallback: If SARIMA fitting fails, produces non-finite/negative values, or
history has fewer than 52 rows, use the annual analogue (observation closest
to target_end_date minus 364 days).

Note: With ~83-138 rows and s=52, seasonal parameters are poorly identified.
The model may effectively reduce to a level or short-memory model, which is
acceptable since the annual analogue fallback provides a strong baseline.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


def main():
    # Read inputs
    with open('./input/task.json') as f:
        task = json.load(f)

    history = pd.read_csv('./input/history.csv', parse_dates=['date'])
    history = history.sort_values('date').reset_index(drop=True)

    target_end_date = pd.Timestamp(task['target_end_date'])
    last_obs_date = history['date'].iloc[-1]

    # Compute horizon in weeks
    h = round((target_end_date - last_obs_date).days / 7)
    h = max(h, 1)  # at least 1 step ahead

    admissions = history['admissions'].values.astype(float)

    # Try SARIMA
    forecast = None
    if len(admissions) >= 52:
        try:
            best_aic = np.inf
            best_result = None

            for p in [0, 1]:
                for q in [0, 1]:
                    for P in [0, 1]:
                        for Q in [0, 1]:
                            try:
                                model = SARIMAX(
                                    admissions,
                                    order=(p, 0, q),
                                    seasonal_order=(P, 0, Q, 52),
                                    enforce_stationarity=False,
                                    enforce_invertibility=False
                                )
                                result = model.fit(disp=False, maxiter=300)
                                if np.isfinite(result.aic) and result.aic < best_aic:
                                    best_aic = result.aic
                                    best_result = result
                            except Exception:
                                continue

            if best_result is not None:
                fc = best_result.get_forecast(steps=h)
                forecast = fc.predicted_mean.iloc[-1]

                if not np.isfinite(forecast) or forecast < 0:
                    forecast = None

        except Exception:
            forecast = None

    # Fallback: annual analogue
    if forecast is None or not np.isfinite(forecast) or forecast < 0:
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (history['date'] - target_analogue_date).abs()
        idx = date_diffs.idxmin()
        forecast = float(history['admissions'].iloc[idx])

    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs('./working', exist_ok=True)
    with open('./working/prediction.json', 'w') as f:
        json.dump({"prediction": forecast}, f)


if __name__ == '__main__':
    main()
```