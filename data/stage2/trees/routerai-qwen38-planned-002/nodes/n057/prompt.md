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

sample_id: n057. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n028-d000", "hypothesis": "Fitting a distance-weighted linear model to observations within a +/-4-week window around (target_end minus 52 weeks), rather than using a single point, will reduce MAE by capturing the local trend within the flu season and reducing sensitivity to single-observation noise. Replacing the hard 28-day threshold with a continuous smooth weight will eliminate discontinuities that cause occasional large errors.", "implementation_instructions": "1. Load history.csv and task.json as in the parent. Sort by date. Compute target_end from task.json. 2. Compute anchor_date = target_end - 52 weeks. 3. Select all rows where |date - anchor_date| <= 28 days (i.e., within +/-4 weeks). Call this window W. 4. If W has at least 2 points: fit a weighted linear regression of admissions on days_since_anchor (x = (date - anchor_date).days), using weights = exp(-|x|/14) so closer points dominate. Predict at x=0 to get seasonal_estimate. If W has exactly 1 point, use that point's value as seasonal_estimate. If W is empty, fall back to last_obs_val. 5. Compute anchor_dist = minimum |date - anchor_date|.days across W (or inf if empty). 6. Compute gap_days = (target_end - last_obs_date).days. 7. Compute smooth weight: w_seasonal = 1 / (1 + exp(-(gap_days - 14) / 7)). This gives w~0.5 at gap=14, w~0.98 at gap=28, w~0.02 at gap=0. 8. Also compute a distance penalty: dist_penalty = min(1.0, anchor_dist / 42.0). Effective seasonal weight = w_seasonal * (1.0 - 0.5 * dist_penalty). This reduces reliance on the seasonal estimate when the anchor is far from the ideal date. 9. forecast = (1 - effective_w) * last_obs_val + effective_w * seasonal_estimate. 10. Add the same trend adjustment as the parent (slope of last 4 vs prior 4 weeks, scaled by gap and seasonal weight). 11. Clamp to max(0, forecast). Write to prediction.json.", "rationale": "The parent selects a single observation closest to target_end minus 52 weeks, which is vulnerable to noise in that one week. The n002 result (MAE 11372) shows that averaging all same-ISO-week observations across years is terrible because flu intensity varies by year, but a local window within one year should be more robust than a single point while still capturing the specific year's pattern. The hard threshold at 28 days creates a discontinuity: if the closest observation is 27 days away, it is used; if 29 days away, the forecast jumps to last_obs_val. A smooth weight based on anchor distance would avoid this.", "title": "Local weighted linear seasonal interpolation with smooth gap blending"}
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
