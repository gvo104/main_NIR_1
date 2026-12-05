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

sample_id: n024. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n011-d001", "hypothesis": "Estimating the short-term epidemic trend from recent observations and projecting it forward to the target date will reduce MAE because influenza admissions often change rapidly (rising or falling) over a few weeks, and the parent's use of a single last observation ignores this trajectory.", "implementation_instructions": "1. Read history.csv and task.json. Parse target_end_date from task.json.\n2. Extract the last N observations where N = min(len(history), 8). Convert dates to numeric (days since first observation in this window).\n3. Fit a simple linear regression (numpy polyfit degree 1) on these N points to estimate slope (per week) and intercept. The slope represents the weekly trend.\n4. Compute target_offset_weeks = (target_end_date - last_observation_date).days / 7.0. If target_offset_weeks is negative (target before last obs, which should not happen), set it to 0.\n5. Compute trend_forecast = intercept + slope * (N - 1 + target_offset_weeks). This projects the linear trend from the last observation to the target date.\n6. If the trend_forecast is negative, clip it to the last observation value (do not extrapolate below zero aggressively).\n7. Compute the seasonal ratio for the target ISO week: for each ISO year in the history, compute the annual mean admissions. For each observation, compute ratio = admissions / annual_mean. Take the median of ratios for observations matching the target ISO week number (fallback to closest circular week if none match).\n8. Apply a mild seasonal correction: forecast = trend_forecast * (1.0 + 0.25 * (seasonal_ratio - 1.0)).\n9. Clip forecast to max(0, forecast).\n10. Write to working/prediction.json as {\"prediction\": forecast}.", "rationale": "The parent uses only the last observation as its base, which implicitly assumes a flat trajectory. During epidemic onset or decline, admissions change substantially week-over-week. When the last observation is from 2-6 weeks before the target, a rising epidemic means the last observation underestimates the target, and a falling epidemic means it overestimates. The ancestor path shows that pure seasonal approaches fail (MAE 9182-11372), but the parent's persistence anchor works well (5663 vs 6332). Adding trend information to the base level should capture the epidemic trajectory without the instability of full seasonal projection, while a mild seasonal ratio correction handles the seasonal position.", "title": "Trend-extrapolated base with mild seasonal ratio correction"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5663.454795758414. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Damped seasonal nudge anchored to last observation for influenza hospital admissions.
Uses persistence (last observation) as the base forecast and applies a 20% damped
multiplicative seasonal adjustment based on the median seasonal ratio for the target
ISO week. This preserves the strong persistence signal while allowing a gentle seasonal
correction, avoiding the large errors from pure seasonal projection in the parent."""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    target_iso = target_end.isocalendar()
    target_iso_week = int(target_iso.week)

    base = float(history["admissions"].iloc[-1])

    # Compute ISO year and week for all history rows
    iso = history["date"].dt.isocalendar()
    hist_iso_year = iso["year"].astype(int).values
    hist_iso_week = iso["week"].astype(int).values
    admissions = history["admissions"].values.astype(float)

    # For each ISO year, compute annual mean
    year_means = {}
    for y in np.unique(hist_iso_year):
        mask = hist_iso_year == y
        year_means[int(y)] = admissions[mask].mean()

    # Compute seasonal_ratio for each observation (admissions / annual_mean)
    seasonal_ratios = np.ones(len(history))
    for i in range(len(history)):
        ym = year_means.get(int(hist_iso_year[i]), 0.0)
        if ym > 1.0:
            seasonal_ratios[i] = admissions[i] / ym

    # Find observations matching target ISO week number
    same_week_mask = hist_iso_week == target_iso_week
    same_week_indices = np.where(same_week_mask)[0]

    if len(same_week_indices) > 0:
        # Use median for robustness
        robust_ratio = float(np.median(seasonal_ratios[same_week_indices]))
    else:
        # Fallback: closest ISO week by circular distance mod 52
        diffs = np.abs(hist_iso_week - target_iso_week)
        circular = np.minimum(diffs, 52 - diffs)
        closest_idx = int(np.argmin(circular))
        robust_ratio = float(seasonal_ratios[closest_idx])

    # Apply damped adjustment: 20% of the seasonal deviation from 1.0
    forecast_val = base * (1.0 + 0.2 * (robust_ratio - 1.0))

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
