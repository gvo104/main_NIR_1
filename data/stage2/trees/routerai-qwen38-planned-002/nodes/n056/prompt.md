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

sample_id: n056. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n027-d001", "hypothesis": "Fitting a local linear trend to observations within +/-4 weeks of target-52w and projecting to the exact anchor date will reduce MAE by capturing whether the prior-year flu season was rising, peaking, or falling at that point, providing a more accurate seasonal phase estimate than a single point or a simple average.", "implementation_instructions": "1. Load history.csv and task.json. Parse target_end_date. 2. Compute anchor_date = target_end - 52 weeks. 3. Select all observations within +/-28 days of anchor_date. If fewer than 3, expand to +/-42 days. If still fewer than 3, fall back to the single closest observation. 4. Fit a linear regression (numpy polyfit degree 1) of admissions vs days-from-anchor_date on the selected window. 5. seasonal_forecast = predicted value at days=0 (i.e., at anchor_date). Clip to max(0, ...). 6. Compute gap_days = (target_end - last_obs_date).days. 7. Blend: w = min(1.0, gap_days / 21.0). forecast = (1-w) * last_obs_val + w * seasonal_forecast. 8. Clip forecast to max(0, forecast). 9. Write to working/prediction.json. No ratio scaling, no cross-season trend.", "rationale": "Influenza admissions follow a sharp seasonal curve. A single point last year (n013, MAE 4599) or a local average (Direction 1) treats the anchor as a static level, ignoring the slope of the seasonal curve. If last year was on the rising flank at the anchor date, the true value at the exact target week is likely higher than the nearest observed point. A local linear fit to 5-9 points around the anchor captures this phase information. The parent's failure with ratio scaling shows that cross-season comparisons are unreliable, but same-season local trajectory is a fundamentally different signal that has not been tried.", "title": "Local seasonal trajectory projection at anchor date"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 4950.706750134462. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Year-over-year level ratio scaling of seasonal anchor for influenza forecasting.
Extends the parent's last-year-same-time lookup by estimating a ratio of current-season
level to same-period last-year level from the most recent K=6 observations and their
52-week-prior matches. The seasonal anchor is scaled by this ratio to correct for
year-to-year intensity shifts. Blends with persistence using gap-dependent weight and
adds a short-term trend adjustment.
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    history = history.sort_values("date").reset_index(drop=True)

    last_obs_date = history["date"].iloc[-1]
    last_obs_val = float(history["admissions"].iloc[-1])
    gap_days = (target_end - last_obs_date).days

    # Seasonal anchor: 52 weeks before target
    anchor_date = target_end - pd.Timedelta(weeks=52)
    diffs = (history["date"] - anchor_date).abs()
    idx = diffs.idxmin()
    last_year_val = float(history["admissions"].loc[idx])
    anchor_dist_days = float(diffs.loc[idx].days)

    if anchor_dist_days <= 28:
        seasonal_forecast = last_year_val
    else:
        seasonal_forecast = last_obs_val

    # Estimate level ratio from last K=6 observations vs their 52-week-prior matches
    K = 6
    start = max(0, len(history) - K)
    recent_vals = []
    prior_vals = []

    for i in range(start, len(history)):
        obs_date = history["date"].iloc[i]
        obs_val = float(history["admissions"].iloc[i])
        prior_date = obs_date - pd.Timedelta(weeks=52)

        prior_diffs = (history["date"] - prior_date).abs()
        prior_idx = prior_diffs.idxmin()
        prior_dist = float(prior_diffs.loc[prior_idx].days)

        if prior_dist <= 21:
            recent_vals.append(obs_val)
            prior_vals.append(float(history["admissions"].loc[prior_idx]))

    if len(recent_vals) >= 3:
        mean_recent = float(np.mean(recent_vals))
        mean_prior = float(np.mean(prior_vals))
        if mean_prior > 1.0:
            ratio = mean_recent / mean_prior
            ratio = float(np.clip(ratio, 0.4, 2.5))
        else:
            ratio = 1.0
    else:
        ratio = 1.0

    adjusted_seasonal = seasonal_forecast * ratio

    # Gap-dependent blend: small gap -> persistence, large gap -> seasonal
    w = min(1.0, gap_days / 28.0)
    forecast_val = (1.0 - w) * last_obs_val + w * adjusted_seasonal

    # Trend adjustment: last 4 vs preceding 4
    if len(history) >= 8:
        last4 = history["admissions"].iloc[-4:]
        prev4 = history["admissions"].iloc[-8:-4]
        slope = float(last4.mean() - prev4.mean())
        if abs(slope) > 0.10 * last_obs_val:
            trend_adj = w * slope * (gap_days / 7.0) * 0.5
            forecast_val += trend_adj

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
