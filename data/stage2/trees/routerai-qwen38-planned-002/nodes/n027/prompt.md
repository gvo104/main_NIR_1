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

sample_id: n027. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n013-d000", "hypothesis": "Scaling the seasonal anchor by a ratio of current-season level to same-period last-year level will reduce MAE by correcting for year-to-year intensity shifts that the parent's raw anchor ignores.", "implementation_instructions": "1. Load history.csv and task.json; parse dates; sort by date.\n2. Compute gap_days = (target_end_date - last_obs_date).days.\n3. Find seasonal anchor: anchor_date = target_end_date - 52 weeks; select the observation whose date is closest to anchor_date (use .days on Timedelta for comparison). Record anchor_value and anchor_dist_days.\n4. If anchor_dist_days > 28, set seasonal_forecast = last_obs_val (same fallback as parent).\n5. Estimate level ratio: take the last K=6 observations from history. For each, compute its 52-week-prior date. Find the observation closest to each of those prior dates. Let recent_vals be the K recent values and prior_vals be the K matched last-year values. Compute ratio = mean(recent_vals) / mean(prior_vals). If any prior match is more than 21 days away, exclude that pair. If fewer than 3 valid pairs remain, set ratio = 1.0. Clip ratio to [0.4, 2.5].\n6. adjusted_seasonal = seasonal_forecast * ratio.\n7. Compute blend weight w = min(1.0, gap_days / 28.0).\n8. forecast = (1.0 - w) * last_obs_val + w * adjusted_seasonal.\n9. Trend adjustment: if len(history) >= 8, compute slope = mean(last 4) - mean(preceding 4). If abs(slope) > 0.10 * last_obs_val, add w * slope * (gap_days / 7.0) * 0.5 to forecast.\n10. Clamp forecast to max(0.0, forecast). Write to prediction.json.", "rationale": "The parent uses the raw last-year-same-time value as its seasonal component. When the current influenza season runs at a different intensity than last year (e.g., 20% higher), the forecast is systematically biased. The history contains 83-138 contiguous weekly observations, so for most origins there is an overlap window where both current and previous-season data exist, enabling a reliable ratio estimate. The parent's MAE of 4599 suggests residual systematic bias from unmodeled level shifts.", "title": "Year-over-year level ratio scaling of seasonal anchor"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 4599.307142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Last-year-same-time lookup with gap-aware persistence blend for influenza forecasting.
Selects the single calendar-closest observation to target_end_date minus 52 weeks as the seasonal
anchor. Blends with persistence using a gap-dependent weight: small gaps favor persistence, large
gaps favor the seasonal analog. Adds a short-term trend adjustment when sufficient recent data
exists. Fix: use .days attribute on Timedelta to extract integer day count for float conversion.
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])

    # Sort by date to ensure correct ordering
    history = history.sort_values("date").reset_index(drop=True)

    last_obs_date = history["date"].iloc[-1]
    last_obs_val = float(history["admissions"].iloc[-1])

    # Gap between last observation and target
    gap_days = (target_end - last_obs_date).days

    # Anchor: 52 weeks before target
    anchor_date = target_end - pd.Timedelta(weeks=52)

    # Find closest observation to anchor_date
    diffs = (history["date"] - anchor_date).abs()
    idx = diffs.idxmin()
    last_year_val = float(history["admissions"].loc[idx])
    anchor_dist_days = float(diffs.loc[idx].days)

    # Seasonal forecast: use last-year value if close enough, else persistence
    if anchor_dist_days <= 28:
        seasonal_forecast = last_year_val
    else:
        seasonal_forecast = last_obs_val

    # Gap-dependent blend weight: small gap -> persistence, large gap -> seasonal
    w = min(1.0, gap_days / 28.0)

    # Base forecast
    forecast_val = (1.0 - w) * last_obs_val + w * seasonal_forecast

    # Trend adjustment: use last 4 vs preceding 4 observations
    twelve_weeks_ago = last_obs_date - pd.Timedelta(weeks=12)
    recent_count = int((history["date"] >= twelve_weeks_ago).sum())

    if len(history) >= 8 and recent_count >= 4:
        last4 = history["admissions"].iloc[-4:]
        prev4 = history["admissions"].iloc[-8:-4]
        slope = float(last4.mean() - prev4.mean())

        if abs(slope) > 0.10 * last_obs_val:
            trend_adj = w * slope * (gap_days / 7.0) * 0.5
            forecast_val += trend_adj

    # Clamp to nonnegative
    forecast_val = max(0.0, forecast_val)

    return forecast_val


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
