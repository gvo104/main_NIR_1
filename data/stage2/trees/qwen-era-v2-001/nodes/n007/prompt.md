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

sample_id: n007. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 10924.285714285714. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Seasonal naive forecast with local smoothing for weekly US influenza hospital admissions.

Improvement over parent (last-value): exploits strong annual seasonality in flu admissions
by forecasting from the same calendar week in prior years, with weighted local averaging
around the seasonal analog date and a 2-year blend for robustness.
"""

import json
import csv
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np


def load_inputs():
    with Path("input/history.csv").open(newline="", encoding="utf-8") as f:
        history = list(csv.DictReader(f))
    with Path("input/task.json").open(encoding="utf-8") as f:
        task = json.load(f)
    return history, task


def seasonal_forecast(target_date, dates_np, admissions, lag_days, window_days=10):
    """Return weighted average of observations near (target - lag_days)."""
    seasonal_target = np.datetime64(target_date - timedelta(days=lag_days))
    diffs = np.abs(dates_np - seasonal_target).astype(np.int64)
    mask = diffs <= window_days
    if not mask.any():
        return None
    # Inverse-distance weighting: closer observations get more weight
    weights = 1.0 / (diffs[mask].astype(float) + 1.0)
    return float(np.average(admissions[mask], weights=weights))


def main():
    history, task = load_inputs()
    if not history:
        raise ValueError("history is empty")

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    dates = np.array([datetime.strptime(r["date"], "%Y-%m-%d") for r in history])
    admissions = np.array([float(r["admissions"]) for r in history])
    dates_np = dates.astype("datetime64[D]")

    # Seasonal forecasts from 1 and 2 years ago
    pred_1yr = seasonal_forecast(target_end_date, dates_np, admissions, lag_days=364)
    pred_2yr = seasonal_forecast(target_end_date, dates_np, admissions, lag_days=728)

    if pred_1yr is not None and pred_2yr is not None:
        # Blend: weight recent year more heavily
        prediction = 0.7 * pred_1yr + 0.3 * pred_2yr
    elif pred_1yr is not None:
        prediction = pred_1yr
    elif pred_2yr is not None:
        prediction = pred_2yr
    else:
        # Fallback: last available observation
        prediction = float(admissions[-1])

    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": prediction}) + "\n", encoding="utf-8"
    )


main()
```

# Response format

Return exactly one fenced Python code block and no prose outside it. The block must contain the complete runnable program, including imports. Begin the program with a short module docstring explaining the chosen modelling improvement.
