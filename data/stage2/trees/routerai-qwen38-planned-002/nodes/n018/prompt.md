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

sample_id: n018. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n008-d001", "hypothesis": "A deterministic seasonal-index approach that computes per-week-of-year medians from available history and applies the target week's index to a recency-weighted level estimate will produce stable seasonal forecasts without relying on state-space convergence, and may outperform ETS on short or gappy histories where the Kalman filter has insufficient data to identify 52 seasonal parameters.", "implementation_instructions": "1. Read history.csv and task.json as before.\n2. Parse dates and extract the ISO week-of-year (1-52) for each row using date.isocalendar()[1].\n3. Compute a recency-weighted level: assign exponential weights w_i = decay^(n-1-i) with decay=0.98 to observations in reverse chronological order, then level = sum(w_i * x_i) / sum(w_i).\n4. For each ISO week w, collect all observations falling in that week. If at least 2 observations exist for week w, compute the median of (x_i / level_i) where level_i is the level computed using only observations up to and including observation i (to avoid look-ahead). If fewer than 2 observations exist for week w, assign index 1.0.\n5. Determine the target ISO week from target_end_date.\n6. Compute the last-observed ISO week from the last row's date.\n7. Compute the seasonal adjustment ratio = index_target_week / index_last_observed_week.\n8. Prediction = level * ratio. Clip to max(0, prediction).\n9. If history has fewer than 10 rows, fall back to the last observation value.\n10. Write prediction to working/prediction.json as {\"prediction\": value}.", "rationale": "The ancestor evidence shows persistence (MAE 6332) beat both seasonal-naive (9299) and seasonally-adjusted persistence (7972), suggesting that naive seasonal methods struggle when the gap between last observation and target is large. A median-based index is more robust to outliers than a single 52-week-prior observation, and using a recency-weighted level (exponential decay over recent values) captures the current epidemic level. This avoids the 52-parameter estimation problem entirely, which is likely why the ETS model was risky on histories as short as 83 rows.", "title": "Median-based seasonal indices with recency-weighted level"}
```

# Selected parent failure

Failure category: execution.

- Traceback (most recent call last):
  File "/workspace/.stage0-8418950b94b1435e9dd93b87ff54fd3b.py", line 12, in <module>
    from statsmodels.tsa.statespace.exponential_smoothing import ETS
ImportError: cannot import name 'ETS' from 'statsmodels.tsa.statespace.exponential_smoothing' (/usr/local/lib/python3.12/site-packages/statsmodels/tsa/statespace/exponential_smoothing.py)

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-fd1c17782a614321ad979a4517886d31.py", line 12, in <module>
    from statsmodels.tsa.statespace.exponential_smoothing import ETS
ImportError: cannot import name 'ETS' from 'statsmodels.tsa.statespace.exponential_smoothing' (/usr/local/lib/python3.12/site-packages/statsmodels/tsa/statespace/exponential_smoothing.py)

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-6cd8b0e5e4c54480ba5ddebdaa81cb0d.py", line 12, in <module>
    from statsmodels.tsa.statespace.exponential_smoothing import ETS
ImportError: cannot import name 'ETS' from 'statsmodels.tsa.statespace.exponential_smoothing' (/usr/local/lib/python3.12/site-packages/statsmodels/tsa/statespace/exponential_smoothing.py)

Container exited with status 1.

Repair the selected parent while preserving the required interface.

# Selected parent implementation

```python
"""ETS state-space model with multiplicative 52-week seasonality for influenza
hospital admission forecasting. Uses statsmodels ETS to jointly estimate level
and seasonal components via Kalman filtering, providing more stable seasonal
forecasts than per-week medians. Handles variable gaps to target_end_date via
forecast horizon. Falls back to persistence on convergence failure or short
history. Deviation: uses maxiter=500 for improved convergence on short series."""

import json
from pathlib import Path
import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.exponential_smoothing import ETS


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
        model = ETS(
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
