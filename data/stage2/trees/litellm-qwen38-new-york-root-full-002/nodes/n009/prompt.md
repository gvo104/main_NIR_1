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

sample_id: n009. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n003-d001", "hypothesis": "The annual analogue captures the seasonal position but ignores year-over-year intensity changes. Scaling the analogue by the ratio of recent activity to the same period last year adjusts for a lighter or heavier current season. This should improve over the unadjusted analogue especially when the current season deviates from last year's level.", "implementation_instructions": "1. Read ./input/task.json for target_end_date. Read ./input/history.csv, parse dates, sort by date. 2. Compute annual analogue: target_analogue_date = target_end_date - 364 days. Find the row closest to this date; call its value A and its date d_A. 3. Compute the ratio R: take the last 4 observations (or fewer if history < 4 rows). For each, find the observation in history whose date is within +/-3 days of (that date - 364 days). Let recent_vals be the last 4 values and corresponding_vals be the matched last-year values. R = mean(recent_vals) / mean(corresponding_vals). 4. If at least 2 of the 4 corresponding observations are found and mean(corresponding_vals) > 0: forecast = R * A. Otherwise: forecast = A (unadjusted analogue). 5. Fallback: if no observation is within 28 days of the annual analogue date, use the median of all admissions as A. If history is empty, forecast = 0. 6. Clip forecast to max(0, forecast). 7. Write {\"prediction\": forecast} to ./working/prediction.json. Required inputs: ./input/history.csv, ./input/task.json. Deterministic, no learned parameters.", "rationale": "In the short_lag case, recent values (0, 5, 7, 15, 55) are far below last year's November levels (88, 178), indicating a lighter 2024 season. The unadjusted analogue (178) would over-predict; a ratio adjustment would scale it down toward the true level.", "title": "Ratio-scaled annual analogue", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-10-12", "2023-11-25"], "expected": "Annual analogue A = 178 (2023-11-25). Recent 4-week mean is (0+5+7+15)/4 = 6.75, which is well below last year's same-period mean (which includes values near 88 and 178 in Nov 2023), so R < 1 and the forecast satisfies 0 < forecast < 178."}}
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
