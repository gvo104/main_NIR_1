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

sample_id: n058. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n028-d001", "hypothesis": "A gradient-boosted tree model trained on in-sample rolling forecast origins (each historical week used as a pseudo-origin predicting the next week) will reduce MAE by learning nonlinear interactions between seasonal position, recent trend, and year-over-year intensity that the linear blend in the parent cannot capture. Trees can condition on features like 'value at same time last year' and 'recent 4-week slope' in a way that adapts the seasonal anchor's contribution based on context.", "implementation_instructions": "1. Load history.csv and task.json. Sort by date. Parse target_end. 2. Build a feature matrix for every row i (from index 52 onward to ensure a same-time-last-year observation exists): features include: (a) iso_week = date.isocalendar().week, (b) iso_week_sin = sin(2*pi*iso_week/52), (c) iso_week_cos = cos(2*pi*iso_week/52), (d) month = date.month, (e) yoy_value = admissions at the observation closest to date minus 52 weeks (NaN if none within 28 days, fill with 0), (f) yoy_gap_days = abs(days between that observation and date-52w), (g) lag1 = admissions at i-1, (h) lag4_mean = mean of admissions at i-4..i-1, (i) slope4 = mean(last 4) - mean(prior 4), (j) max12 = max of last 12 admissions, (k) min12 = min of last 12, (l) gap_to_next = always 7 (since we predict next week in training). 3. Target for training row i is admissions at i+1 (the next week's value). 4. Train LightGBM (n_estimators=200, learning_rate=0.05, max_depth=3, min_child_samples=10, subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=1.0, deterministic=True, seed=42). Use early stopping with the last 20% of training rows as validation (split by time order, not random). 5. For the actual prediction: construct the feature vector for a pseudo-row at target_end using the same feature definitions (yoy_value from the observation closest to target_end-52w, lag features from the last available observations, gap_to_next = actual gap_days). 6. Get model prediction. 7. Compute parent_forecast (same as parent's seasonal-anchor-blend logic) as a fallback/blend. 8. Final prediction = 0.6 * lgbm_pred + 0.4 * parent_pred. If lgbm_pred is non-finite or negative, use parent_pred alone. 9. Clamp to max(0, final). Write to prediction.json.", "rationale": "The parent's MAE (4599.3) equals n013's MAE exactly, meaning the ETS component added no value. The remaining error likely comes from cases where the simple linear blend of persistence and seasonal anchor is miscalibrated. A tree model can learn when to trust the seasonal anchor more or less based on the local context (e.g., if recent trend is sharply rising, the model can upweight the seasonal component; if the last year's value at that time was an outlier, it can downweight it). With 83-138 rows, we get roughly 70-120 training samples per origin, which is sufficient for a shallow LightGBM model with regularization.", "title": "LightGBM with calendar, lag, and trend features trained on rolling origins"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 4599.307142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Additive ETS with 52-week seasonality and damped trend for influenza forecasting.
Fits statsmodels ExponentialSmoothing to jointly estimate level, trend, and seasonal
shape from all available data. Blends with parent's seasonal-anchor approach,
weighting ETS more heavily when more seasonal cycles are available in the history.
Falls back to parent logic if ETS fails or produces non-finite results.
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def parent_forecast(history, task):
    """Original parent: seasonal anchor blended with gap-dependent persistence."""
    target_end = pd.Timestamp(task["target_end_date"])
    history = history.sort_values("date").reset_index(drop=True)
    last_obs_date = history["date"].iloc[-1]
    last_obs_val = float(history["admissions"].iloc[-1])
    gap_days = (target_end - last_obs_date).days
    anchor_date = target_end - pd.Timedelta(weeks=52)
    diffs = (history["date"] - anchor_date).abs()
    idx = diffs.idxmin()
    last_year_val = float(history["admissions"].loc[idx])
    anchor_dist_days = float(diffs.loc[idx].days)
    if anchor_dist_days <= 28:
        seasonal_forecast = last_year_val
    else:
        seasonal_forecast = last_obs_val
    w = min(1.0, gap_days / 28.0)
    forecast_val = (1.0 - w) * last_obs_val + w * seasonal_forecast
    twelve_weeks_ago = last_obs_date - pd.Timedelta(weeks=12)
    recent_count = int((history["date"] >= twelve_weeks_ago).sum())
    if len(history) >= 8 and recent_count >= 4:
        last4 = history["admissions"].iloc[-4:]
        prev4 = history["admissions"].iloc[-8:-4]
        slope = float(last4.mean() - prev4.mean())
        if abs(slope) > 0.10 * last_obs_val:
            trend_adj = w * slope * (gap_days / 7.0) * 0.5
            forecast_val += trend_adj
    return max(0.0, forecast_val)


def ets_forecast(history, task):
    """Fit additive ETS with 52-week seasonality and damped trend."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    target_end = pd.Timestamp(task["target_end_date"])
    history = history.sort_values("date").reset_index(drop=True)
    s = history.set_index("date")["admissions"].astype(float)
    s = s.resample("7D").last().dropna()
    if len(s) < 60:
        return None
    last_date = s.index[-1]
    gap_days = (target_end - last_date).days
    n_steps = round(gap_days / 7)
    if n_steps <= 0:
        return float(s.iloc[-1])
    try:
        model = ExponentialSmoothing(
            s,
            trend="add",
            seasonal="add",
            seasonal_periods=52,
            damped_trend=True,
            initialization_method="estimated",
        )
        fitted = model.fit(method="L-BFGS-B", maxiter=500)
        fc = fitted.forecast(n_steps)
        if isinstance(fc, pd.DataFrame):
            pred = float(fc.iloc[-1, 0])
        else:
            pred = float(fc.iloc[-1])
        if np.isfinite(pred) and pred >= 0:
            return pred
        return None
    except Exception:
        return None


def forecast(history, task):
    ets_pred = ets_forecast(history, task)
    parent_pred = parent_forecast(history, task)
    if ets_pred is not None:
        n = len(history)
        # Weight ETS more when we have closer to 2+ full seasonal cycles
        w_ets = min(1.0, max(0.35, (n - 52) / 52.0))
        pred = w_ets * ets_pred + (1.0 - w_ets) * parent_pred
    else:
        pred = parent_pred
    return max(0.0, float(pred))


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
