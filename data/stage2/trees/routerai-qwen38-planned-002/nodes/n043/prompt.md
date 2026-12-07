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

sample_id: n043. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n021-d000", "hypothesis": "Multiplying the last observation by a damped seasonal ratio (target-seasonal-anchor divided by the last observation's own seasonal counterpart) will outperform pure persistence by correcting for seasonal position, while avoiding the global-trend bias that caused the parent to fail.", "implementation_instructions": "1. Parse history.csv and task.json as in the parent. Extract dates and values arrays.\n2. If n < 4, return max(0, last value).\n3. Compute target_end_date from task.json.\n4. Find the index of the observation nearest to 52 weeks before target_end_date (target_seasonal_anchor). Use circular week-of-year distance as tiebreaker; prefer the most recent match.\n5. Find the index of the observation nearest to 52 weeks before the date of the last observation (last_seasonal_counterpart). Same circular matching.\n6. If last_seasonal_counterpart is not found (insufficient history), return max(0, last_value) as pure persistence.\n7. Compute raw_ratio = target_seasonal_anchor_value / max(last_seasonal_counterpart_value, 1.0).\n8. Dampen the ratio toward 1.0: damped_ratio = 1.0 + 0.6 * (raw_ratio - 1.0). This prevents extreme ratios from causing large errors.\n9. Optionally, if raw_ratio > 4 or raw_ratio < 0.25, use a stronger damping factor of 0.3 instead of 0.6.\n10. Forecast = last_value * damped_ratio.\n11. Clip to max(0.0, forecast).\n12. Write to ./working/prediction.json as {\"prediction\": value}.", "rationale": "Persistence (n000) achieved the best MAE of 6332, showing the last observation is a strong level estimator. The parent (n021) fit a global linear trend over 83 weeks of strongly seasonal data, biasing the slope toward seasonal movement and amplifying error over the up-to-29-week extrapolation gap. A multiplicative ratio avoids both problems: it needs no trend fit, scales naturally with level, and the ratio is computed between two seasonal anchors that are close in calendar time (both roughly one year apart from their reference points), making it stable.", "title": "Multiplicative seasonal ratio anchored to last observation"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 10836.342005962282. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Linear trend with seasonal residual averaging. Fits OLS linear trend to capture level drift, then adds a seasonally-weighted average of residuals from observations near the target week-of-year. This directly models the two dominant components (level and seasonal position) without the parent's backtest-weighting misalignment that dilutes signal when the forecast horizon is long."""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)
    n = len(values)

    if n == 0:
        return 0.0
    if n < 6:
        return max(0.0, float(values[-1]))

    # Time index in weeks from first observation
    date_0 = dates[0]
    t = (dates - date_0).days.values / 7.0

    # Fit OLS linear trend: y = a + b*t
    A = np.vstack([np.ones(n), t]).T
    coeffs, _, _, _ = np.linalg.lstsq(A, values, rcond=None)
    a, b = coeffs

    # Residuals
    residuals = values - (a + b * t)

    # Target time in weeks
    t_target = (target_end - date_0).days / 7.0

    # ISO week-of-year for target and each observation
    woy_target = target_end.isocalendar().week
    woys = np.array([d.isocalendar().week for d in dates], dtype=int)

    # Circular week-of-year distance (1-52 scale)
    d = np.abs(woys - woy_target)
    d = np.minimum(d, 52 - d)

    # Select observations within 3 weeks of target Woy; expand if too few
    mask = d <= 3
    if mask.sum() < 2:
        mask = d <= 6
    if mask.sum() < 2:
        mask = d <= 10

    if mask.sum() == 0:
        # No seasonal matches; pure trend extrapolation
        pred = a + b * t_target
    else:
        # Exponentially weighted average of seasonal residuals
        w = np.exp(-d[mask].astype(float) / 3.0)
        avg_r = np.average(residuals[mask], weights=w)
        pred = (a + b * t_target) + avg_r

    return max(0.0, float(pred))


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
