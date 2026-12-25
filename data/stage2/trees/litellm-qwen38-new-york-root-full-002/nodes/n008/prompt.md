# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released data overview

history.csv columns: date (Saturday), admissions (nonnegative integer)
Representative released history at the first validation origin:
- issue_date: 2024-09-25
- reference_date: 2024-09-28
- target_end_date: 2024-10-05
- rows: 83
- date range: 2022-10-01 through 2024-04-27

Representative history.csv rows:
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n008. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n003-d000", "hypothesis": "The SARIMA(s=52) is poorly identified on 83-138 rows and hurts both regimes. For the 28 short-lag origins (h=2), the last observation is a strong predictor of the target 2 weeks ahead. For the 7 long-lag origins (h=23-29), the annual analogue (observation ~364 days before target) captures the seasonal position. A simple lag-based switch between these two methods should dramatically reduce MAE versus the parent.", "implementation_instructions": "1. Read ./input/task.json to get target_end_date. Read ./input/history.csv, parse dates, sort by date. 2. Compute h = round((target_end_date - last_obs_date).days / 7); h = max(h, 1). 3. If h <= 4: forecast = last observed admissions value (persistence). 4. If h > 4: compute target_analogue_date = target_end_date - 364 days. Find the row in history whose date is closest to target_analogue_date (minimum absolute day difference). forecast = that row's admissions value. 5. Fallback: if history has 0 rows, forecast = 0. If the closest observation to the annual analogue date is more than 28 days away, use the median of all admissions values instead. 6. Clip forecast to max(0, forecast). 7. Write {\"prediction\": forecast} to ./working/prediction.json. Required inputs: ./input/history.csv, ./input/task.json. No learned parameters; deterministic.", "rationale": "The parent's MAE (532.71) is 44% worse than the persistence baseline (370.46), indicating the SARIMA actively degrades forecasts in both the short-lag and long-lag regimes. With only 1.5-2.5 seasonal cycles of data, the seasonal ARIMA parameters are not identifiable, and the model's 'valid' outputs are unreliable.", "title": "Lag-adaptive hybrid: persistence for short-lag, annual analogue for long-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-10-26", "2023-11-25"], "expected": "h = round((2024-11-23 - 2024-11-09).days/7) = 2 <= 4, so the persistence branch is taken and forecast equals 55 (the admissions value at 2024-11-09)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 532.7142857142857. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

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
    with open("./input/task.json") as f:
        task = json.load(f)

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    target_end_date = pd.Timestamp(task["target_end_date"])
    last_obs_date = history["date"].iloc[-1]

    # Compute horizon in weeks
    h = round((target_end_date - last_obs_date).days / 7)
    h = max(h, 1)  # at least 1 step ahead

    admissions = history["admissions"].values.astype(float)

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
                                    enforce_invertibility=False,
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
        date_diffs = (history["date"] - target_analogue_date).abs()
        idx = date_diffs.idxmin()
        forecast = float(history["admissions"].iloc[idx])

    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
