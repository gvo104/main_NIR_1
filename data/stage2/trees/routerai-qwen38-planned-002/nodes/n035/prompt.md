# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n035. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n017-d000", "hypothesis": "A 2-harmonic Fourier seasonal curve (4 parameters + intercept) captures the dominant influenza seasonality far more robustly than 52 discrete indices or a full ETS state-space model, because it matches the single-peak-per-year structure with minimal degrees of freedom. Blending the seasonally-adjusted value with persistence using a gap-size-dependent weight prevents degradation on origins with small gaps. Expected MAE below 6332.", "implementation_instructions": "1. Load history.csv and task.json. Parse dates. Extract target_end_date, last_observed_date, and last_value.\n2. Compute gap_weeks = round((target_end_date - last_observed_date).days / 7). If gap_weeks <= 2, return max(0, last_value) directly (persistence for small gaps).\n3. Assign each observation a continuous week index: w_i = (date_i - first_date).days / 7.0. This gives a smooth time axis in weeks.\n4. Build design matrix X with columns: intercept, cos(2*pi*w/52), sin(2*pi*w/52), cos(4*pi*w/52), sin(4*pi*w/52). Use numpy.\n5. Fit OLS: beta = lstsq(X, log(values + 1)). The +1 avoids log(0). Store fitted seasonal component: s(w) = exp(X @ beta) - 1 is not needed; instead compute the multiplicative seasonal factor as exp of the non-intercept part: seasonal(w) = exp(sum of Fourier terms at w, excluding intercept).\n6. Compute s_target = seasonal(w at target_end_date) and s_last = seasonal(w at last_observed_date). The ratio r = s_target / s_last.\n7. Compute alpha = min(1.0, gap_weeks / 10.0). This ramps from 0 (pure persistence at gap=0) to 1 (full seasonal adjustment at gap>=10 weeks).\n8. prediction = last_value * (1 - alpha) + last_value * r * alpha = last_value * (1 + alpha * (r - 1)).\n9. Clip prediction to max(0.0, prediction). Write to working/prediction.json.\n10. If len(values) < 30 or any exception occurs, fall back to max(0, last_value).", "rationale": "The parent ETS model (n017) ties persistence exactly at 6332.71, indicating its seasonal adjustment is net-zero across origins. The 52-index approach (n003, MAE 7971) overfits with only 83-138 observations. The seasonal naive (n001, MAE 9299) shows that raw 52-week lookback is unreliable. A 2-harmonic Fourier curve uses only 5 parameters, is smooth, and directly encodes the known single-annual-peak structure of influenza. The gap-adaptive blend ensures small-gap origins (where persistence already works) are unaffected while large-gap origins (up to 29 weeks) receive meaningful seasonal correction.", "title": "Fourier harmonic seasonal adjustment with gap-adaptive blending"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6332.714285714285. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Fix ETS import to ExponentialSmoothing, same model spec. The parent failed
solely due to an incorrect import name (ETS vs ExponentialSmoothing). This
version uses the correct class name while preserving the multiplicative
52-week seasonal state-space model with additive error. The model jointly
estimates level and seasonal components via Kalman filtering, providing
stable seasonal forecasts for influenza hospital admissions. Falls back to
persistence on convergence failure or short history (<60 rows)."""

import json
from pathlib import Path
import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)

    if len(values) == 0:
        return 0.0

    # Ensure positive values for multiplicative seasonality
    offset = 0.0
    if np.min(values) <= 0:
        offset = 1.0
        values = values + offset

    last_val = float(values[-1])

    # Fallback for very short history
    if len(values) < 60:
        return max(0.0, float(last_val - offset))

    try:
        model = ExponentialSmoothing(
            values,
            trend="none",
            damped_trend=False,
            seasonal="multiplicative",
            seasonal_periods=52,
            initialization_level="cf",
            initialization_seasonal="heuristic",
            error="additive",
            damped_seasonal=False,
        ).fit(disp=False, maxiter=500)

        last_date = dates[-1]
        gap_weeks = int(round((target_end - last_date).days / 7))

        if gap_weeks <= 0:
            forecast_value = float(model.fittedvalues[-1])
        else:
            fc = model.forecast(gap_weeks)
            forecast_value = float(np.asarray(fc).flatten()[-1])

        prediction = max(0.0, forecast_value - offset)
        return prediction
    except Exception:
        return max(0.0, float(last_val - offset))


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```

# Response format

Return exactly one fenced Python code block and no prose outside it. The block must contain the complete runnable program, including imports. Begin the program with a short module docstring explaining the chosen modelling improvement.

Recommended response length: no more than 200 lines and approximately 12000 characters, including the code block. Keep the module docstring under 120 words. These are conciseness guidelines, not a reason to omit necessary logic or return an incomplete program. Prefer a compact implementation over a large experiment framework; return one candidate only.

Response structure example (interface only, not a modelling suggestion):
```python
"""Summarize the hypothesis, actual implementation, and any necessary deviations."""
import json
from pathlib import Path
import pandas as pd

def forecast(history, task):
    # Replace this placeholder with the complete chosen method.
    ...

history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(json.dumps({"prediction": prediction}, allow_nan=False))
```
Your actual answer must implement forecast completely, return a finite nonnegative number, and contain no ellipsis, placeholders, omitted sections, or additional code blocks. End the answer immediately after the closing Python fence.
