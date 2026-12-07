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

sample_id: n036. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n017-d001", "hypothesis": "Taking the direct ratio of the observed value nearest to (target_end - 52 weeks) divided by the observed value nearest to (last_observed_date - 52 weeks), then applying it multiplicatively to last_value, captures the seasonal shift using actual data from the prior year without any parametric model. Clipping the ratio to [0.25, 4.0] prevents extreme adjustments from noisy or anomalous single-week observations. Expected to reduce MAE on large-gap origins where the seasonal shift is substantial.", "implementation_instructions": "1. Load history.csv and task.json. Parse dates into a DatetimeIndex. Extract target_end_date, last_observed_date = dates[-1], last_value = values[-1].\n2. Compute gap_weeks = round((target_end_date - last_observed_date).days / 7). If gap_weeks <= 2, return max(0, last_value).\n3. Compute target_last_year = target_end_date - 364 days (52 weeks). Compute last_last_year = last_observed_date - 364 days.\n4. Find the observation in history whose date is closest to target_last_year. Call its value y_t. If no observation exists within 21 days of target_last_year, fall back to persistence: return max(0, last_value).\n5. Find the observation in history whose date is closest to last_last_year. Call its value y_l. If no observation exists within 21 days of last_last_year, fall back to persistence.\n6. If y_l < 50, fall back to persistence (ratio would be unstable with a near-zero denominator).\n7. Compute ratio = y_t / y_l. Clip ratio to [0.25, 4.0].\n8. Compute alpha = min(1.0, gap_weeks / 8.0) to blend gradually. prediction = last_value * (1 + alpha * (ratio - 1)).\n9. Clip prediction to max(0.0, prediction). Write to working/prediction.json.\n10. If len(values) < 60 or any exception occurs, fall back to max(0, last_value).", "rationale": "Influenza admissions show strong year-over-year similarity in timing and shape. The ratio y(target-52w)/y(last-52w) directly measures how the seasonal level changed between the last-observed week and the target week in the previous year. This is a nonparametric, data-driven seasonal adjustment that requires no model fitting. Unlike n001 (which used the absolute value 52 weeks back and scored 9299), this approach preserves the current level information from last_value while only transferring the relative seasonal change. Unlike n003 (which used smoothed indices and scored 7971), this uses the actual prior-year values which may better reflect the specific seasonal intensity. The clipping handles cases where one of the reference values is very small.", "title": "Empirical year-over-year ratio with robustness clipping"}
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
