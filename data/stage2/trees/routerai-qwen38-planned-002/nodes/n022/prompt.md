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

sample_id: n022. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n010-d001", "hypothesis": "Explicitly weighting persistence and seasonal-naive by the actual forecast horizon (rather than by 1-step backtest MAE) will improve MAE because the parent's backtest criterion is misaligned: it measures 1-week-ahead skill but the true horizon ranges from 1 to 29 weeks, so the optimal predictor mix changes dramatically with horizon.", "implementation_instructions": "1. Load history.csv and task.json as in the parent. Parse dates (DatetimeIndex) and values (float array).\n2. Compute h = (target_end_date - dates[-1]).days / 7.0 (forecast horizon in weeks, can be fractional).\n3. Compute persistence_pred = values[-1].\n4. Compute seasonal_pred: find the observation whose date is closest to (target_end_date - 364 days). Let dist_s = |closest_date - (target_end_date - 364 days)| in days. seasonal_pred = that observation's value. If no observation exists within 90 days of the 52-week-back reference, set dist_s = 90 and seasonal_pred = values[-1] (degenerate case).\n5. Compute confidence weights: conf_p = exp(-h / 6.0) (persistence confidence decays over ~6 weeks). conf_s = exp(-dist_s / 14.0) * exp(-h / 20.0) (seasonal confidence depends on data proximity to the 52-week point AND the horizon, since longer horizons make seasonal extrapolation less reliable).\n6. If conf_p + conf_s < 1e-6, set forecast = persistence_pred.\n7. Otherwise: forecast = (conf_p * persistence_pred + conf_s * seasonal_pred) / (conf_p + conf_s).\n8. Apply a floor: forecast = max(0.0, forecast).\n9. Optional refinement: if h <= 1.5, use only persistence_pred (no blend needed). If h > 20 and dist_s > 60, use only persistence_pred (seasonal data too stale).\n10. Write prediction to working/prediction.json as before.", "rationale": "Persistence (n000, MAE 6332) dominates when the gap is small because the last value is nearly the target. Seasonal naive (n001, MAE 9298) should dominate when the gap is large because it anchors to the same season. The parent blends all six predictors with weights from 1-step backtests, which cannot distinguish between a 1-week and a 29-week forecast. An explicit horizon-based confidence function directly encodes the correct behavior: confidence in persistence decays exponentially with horizon, while confidence in seasonal-naive depends on data availability at the 52-week-back point.", "title": "Horizon-aware confidence-blended persistence and seasonal naive"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 8909.05166916513. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Backtest-weighted ensemble of local level predictors. Six simple predictors (persistence, mean_4, mean_8, median_13, seasonal_naive, ema_4) are backtested on the last K historical points. Each is weighted inversely by its backtest MAE, and the final forecast is the weighted average. This adapts to the local regime at each origin without parametric assumptions about seasonal shape."""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def _seasonal_naive_at(dates, values, target_date):
    """Value nearest to 52 weeks before target_date using all available data."""
    ref = target_date - pd.Timedelta(days=364)
    diffs = np.abs((dates - ref).days.values)
    if len(diffs) == 0:
        return float(values[0])
    k = min(3, len(diffs))
    top_k = np.argsort(diffs, kind="stable")[:k]
    w = np.exp(-diffs[top_k] / 14.0)
    return float(np.average(values[top_k], weights=w))


def _seasonal_naive_before(dates, values, i):
    """Seasonal naive for backtest: nearest to 52 weeks before dates[i], using data before i."""
    if i == 0:
        return float(values[0])
    ref = dates[i] - pd.Timedelta(days=364)
    sub_dates = dates[:i]
    sub_vals = values[:i]
    diffs = np.abs((sub_dates - ref).days.values)
    if len(diffs) == 0:
        return float(sub_vals[0])
    k = min(3, len(diffs))
    top_k = np.argsort(diffs, kind="stable")[:k]
    w = np.exp(-diffs[top_k] / 14.0)
    return float(np.average(sub_vals[top_k], weights=w))


def _ema_last(values, i, span=4, window=8):
    """EWM of last min(window, i) values before index i with given span."""
    start = max(0, i - window)
    sub = values[start:i]
    if len(sub) == 0:
        return float(values[0])
    s = pd.Series(sub).ewm(span=span).mean()
    return float(s.iloc[-1])


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)
    n = len(values)

    if n == 0:
        return 0.0
    if n < 4:
        return max(0.0, float(values[-1]))

    # Backtest predictors: each predicts values[i] using only data before index i
    def pred_persistence(i):
        return float(values[i - 1])

    def pred_mean_4(i):
        start = max(0, i - 4)
        return float(np.mean(values[start:i]))

    def pred_mean_8(i):
        start = max(0, i - 8)
        return float(np.mean(values[start:i]))

    def pred_median_13(i):
        start = max(0, i - 13)
        return float(np.median(values[start:i]))

    def pred_seasonal(i):
        return _seasonal_naive_before(dates, values, i)

    def pred_ema(i):
        return _ema_last(values, i, span=4, window=8)

    predictors = [
        pred_persistence,
        pred_mean_4,
        pred_mean_8,
        pred_median_13,
        pred_seasonal,
        pred_ema,
    ]

    # Backtest on last K points
    K = min(6, n - 1)
    mae = np.zeros(len(predictors))
    for j in range(K):
        i = n - 1 - j
        actual = values[i]
        for p_idx, pred_fn in enumerate(predictors):
            mae[p_idx] += abs(pred_fn(i) - actual)
    mae /= K

    # Inverse-MAE weights
    weights = 1.0 / (mae + 1.0)
    weights /= weights.sum()

    # Compute each predictor's value at the actual origin
    actual_preds = np.array(
        [
            float(values[-1]),
            float(np.mean(values[-min(4, n) :])),
            float(np.mean(values[-min(8, n) :])),
            float(np.median(values[-min(13, n) :])),
            _seasonal_naive_at(dates, values, target_end),
            _ema_last(values, n, span=4, window=8),
        ]
    )

    pred = float(np.average(actual_preds, weights=weights))
    return max(0.0, pred)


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
