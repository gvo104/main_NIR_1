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

sample_id: n050. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n024-d001", "hypothesis": "Computing the current epidemic intensity as the ratio of recent level to its seasonal expectation, then projecting that intensity onto the target date's seasonal expectation, will reduce MAE because it directly maps the current epidemic trajectory onto the seasonal shape rather than applying a small correction to a single point.", "implementation_instructions": "1. Read history.csv and task.json. Parse target_end_date, compute target_iso_week.\n2. Compute last_obs = admissions.iloc[-1], last_date = date.iloc[-1], gap_weeks = (target_end - last_date).days / 7.0 (clip to 0).\n3. Compute ISO year/week for all rows. Compute year_means for each ISO year present.\n4. Compute seasonal_expectation for each row: for row i, find all rows with the same ISO week (any year), take the median of their admissions values. If no same-week match, use the median of the 3 nearest weeks (circular). This gives a 'seasonal curve' value per row.\n5. Compute recent_level = mean of the last min(6, len(history)) admissions values.\n6. Compute seasonal_at_last = the seasonal_expectation value corresponding to the ISO week of last_date (use median of same-week historical values; if none, use nearest week).\n7. If seasonal_at_last > 1: intensity = recent_level / seasonal_at_last. Else: intensity = 1.0.\n8. Compute seasonal_at_target = seasonal_expectation for target_iso_week (median of same-week historical values; if none, nearest week).\n9. seasonal_forecast = intensity * seasonal_at_target. Clip to max(0, seasonal_forecast).\n10. Blend with persistence: weight = 1.0 / (1.0 + gap_weeks / 6.0). forecast = weight * seasonal_forecast + (1.0 - weight) * last_obs.\n11. If gap_weeks < 2, increase trust in seasonal_forecast: weight = min(1.0, weight * 1.5).\n12. Clip forecast to max(0, forecast). Write prediction.json.", "rationale": "The parent's approach treats the seasonal adjustment as a small multiplicative nudge on the last observation, which works when the last observation is near the target date but becomes less meaningful with large gaps. n005 (MAE 9182) used a multiplicative seasonal ratio but anchored to year means rather than recent level, making it too sensitive to year-to-year intensity shifts. n011 (MAE 5663) showed that anchoring to the recent level is critical. A ratio-projection approach that computes intensity = recent_level / seasonal_at_last_week and then forecasts intensity * seasonal_at_target_week captures both the current epidemic state and the seasonal shape in one coherent mechanism, and blending with persistence handles large gaps.", "title": "Epidemic-intensity ratio projected onto seasonal curve with persistence blend"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6027.408097755339. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Trend-extrapolated base with mild seasonal ratio correction for influenza admissions.
Fits a linear trend on the last up-to-8 observations, projects forward to the target date,
and blends with persistence using a gap-dependent weight to avoid unreliable long-range
extrapolation. A 25%-weighted seasonal ratio adjustment handles seasonal position.
This improves on the parent's pure persistence by capturing short-term epidemic dynamics
(rising/falling) while remaining stable for large observation-to-target gaps."""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    target_iso_week = int(target_end.isocalendar().week)

    last_obs = float(history["admissions"].iloc[-1])
    last_date = history["date"].iloc[-1]

    target_offset_days = (target_end - last_date).days
    target_offset_weeks = target_offset_days / 7.0
    if target_offset_weeks < 0:
        target_offset_days = 0
        target_offset_weeks = 0.0

    # Fit linear trend on last N observations using day offsets from last obs
    N = min(len(history), 8)
    if N >= 2:
        window = history.iloc[-N:]
        dates = window["date"].values
        x = np.array([(d - last_date).days for d in dates], dtype=float)
        y = window["admissions"].values.astype(float)

        if np.std(x) > 1e-10:
            slope, intercept = np.polyfit(x, y, 1)
            trend_forecast = intercept + slope * target_offset_days
        else:
            trend_forecast = last_obs
    else:
        trend_forecast = last_obs

    # Clip negative trend to last observation
    if trend_forecast < 0:
        trend_forecast = last_obs

    # Blend trend with persistence: trust trend more when gap is small
    weight = 1.0 / (1.0 + target_offset_weeks / 4.0)
    blended = weight * trend_forecast + (1.0 - weight) * last_obs

    # Seasonal ratio correction
    iso = history["date"].dt.isocalendar()
    hist_iso_year = iso["year"].astype(int).values
    hist_iso_week = iso["week"].astype(int).values
    admissions = history["admissions"].values.astype(float)

    year_means = {}
    for yr in np.unique(hist_iso_year):
        mask = hist_iso_year == yr
        year_means[int(yr)] = admissions[mask].mean()

    seasonal_ratios = np.ones(len(history))
    for i in range(len(history)):
        ym = year_means.get(int(hist_iso_year[i]), 0.0)
        if ym > 1.0:
            seasonal_ratios[i] = admissions[i] / ym

    same_week_mask = hist_iso_week == target_iso_week
    same_week_indices = np.where(same_week_mask)[0]

    if len(same_week_indices) > 0:
        robust_ratio = float(np.median(seasonal_ratios[same_week_indices]))
    else:
        diffs = np.abs(hist_iso_week - target_iso_week)
        circular = np.minimum(diffs, 52 - diffs)
        closest_idx = int(np.argmin(circular))
        robust_ratio = float(seasonal_ratios[closest_idx])

    # Apply mild seasonal correction
    forecast_val = blended * (1.0 + 0.25 * (robust_ratio - 1.0))

    return max(0.0, float(forecast_val))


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
