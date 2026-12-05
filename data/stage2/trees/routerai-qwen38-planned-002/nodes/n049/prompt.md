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

sample_id: n049. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n024-d000", "hypothesis": "Anchoring to the last observation and applying a data-adaptive damped seasonal correction from a wider ±3-week window will reduce MAE below 5663 because it captures seasonal position more robustly than the parent's trend extrapolation while avoiding the over-extrapolation that hurt n024.", "implementation_instructions": "1. Read history.csv and task.json as in the parent. Parse target_end_date.\n2. Compute last_obs = admissions.iloc[-1], last_date = date.iloc[-1], gap_weeks = (target_end - last_date).days / 7.0 (clip to 0 if negative).\n3. Compute ISO year and week for all history rows. Compute target_iso_week = target_end_date.isocalendar().week.\n4. For each history row, compute year_mean = mean of admissions for that ISO year. Compute seasonal_ratio[i] = admissions[i] / year_mean[i] (guard year_mean > 1).\n5. Build a candidate pool: all rows whose ISO week is within ±3 of target_iso_week (circular distance on 52-week cycle). If pool is empty, fall back to the single closest week.\n6. Compute the seasonal ratio estimate as the median of seasonal_ratio over the candidate pool.\n7. Compute consistency = 1.0 / (1.0 + std(seasonal_ratio in pool) / (abs(median) + 1e-6)). This is high when the seasonal pattern is consistent across years.\n8. Set base_alpha = 0.25 * consistency (range roughly 0.1 to 0.25).\n9. Apply gap penalty: if gap_weeks > 4, multiply alpha by max(0.5, 1.0 - (gap_weeks - 4) / 20.0). This reduces seasonal trust when the epidemic may have evolved.\n10. forecast = last_obs * (1.0 + alpha * (ratio_estimate - 1.0)). Clip to max(0, forecast).\n11. Write prediction.json as before.", "rationale": "n011 (MAE 5663) used persistence + 20% damped seasonal nudge and outperformed the parent n024 (MAE 6027) which added trend extrapolation. The trend component clearly hurt, especially with gaps up to 203 days. n011's fixed 20% damping and exact same-ISO-week ratio may be suboptimal: a wider window gives more stable ratio estimates, and adaptive damping (higher when seasonal pattern is consistent across years, lower when noisy) should reduce forecast error in both stable and volatile regimes.", "title": "Persistence with adaptive multi-week seasonal ratio and gap-aware damping"}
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
