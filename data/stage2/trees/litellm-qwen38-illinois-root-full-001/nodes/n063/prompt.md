# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n063. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n030-d001", "hypothesis": "The YoY intensity ratio is only meaningful when recent observations and the target share the same seasonal phase. In long-lag (spring observations, winter target), the spring-to-spring ratio (e.g., 86/19 ≈ 4.5) does not predict the winter-to-winter relationship and inflates the forecast far above reasonable bounds. Gating the ratio by seasonal proximity (ISO week-of-year difference ≤ 13) and falling back to raw SWLY in cross-season cases eliminates extreme over-predictions in the 7 long-lag origins while preserving the ratio's benefit in the 28 short-lag origins.", "implementation_instructions": "1. Read ./input/history.csv (parse date) and ./input/task.json (target_end_date). 2. Compute swly_date = target_end_date - 364 days. Find nearest row within ±7 days; if found, swly = float(admissions), else swly = None. 3. Season gate: compute ISO week-of-year (isocalendar week) for the last observation date and for swly_date. diff = abs(woly_last - woly_swly); diff = min(diff, 52 - diff). same_season = (diff <= 13). 4. If swly is None: fallback to 4-week linear trend extrapolation (same as parent), clamped ≥ 0. 5. If swly is not None and same_season: compute ratios from last min(4,n) observations. For each, find its SWLY counterpart (obs_date - 364, within ±7 days). If counterpart found and its admissions > 0, record ratio = obs/swly_obs. If ≥ 2 valid ratios: ratio = median(ratios), capped to [0.3, 3.0]. forecast = swly * ratio. If < 2 valid ratios: forecast = swly. 6. If swly is not None and not same_season: forecast = swly (raw, no ratio). 7. Clamp forecast ≥ 0. Write {\"prediction\": forecast} to ./working/prediction.json.", "rationale": "In the long_lag case, the last observation (2024-04-27, 86 admissions) has a SWLY counterpart (2023-04-29, 19 admissions) giving ratio ≈ 4.5. The parent applies this to the November SWLY (72), yielding ~324. The last observation is in ISO week ~17 (spring) while the SWLY target is in week ~47 (autumn); the 30-week gap confirms a cross-season mismatch where the ratio is uninformative.", "title": "Season-gated ratio: apply YoY ratio only in same-season regime", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Last obs 2024-04-27 (ISO week ~17) vs SWLY 2023-11-18 (ISO week ~47): |17-47|=30 > 13, cross-season gate triggers. Forecast = raw SWLY = 72, no ratio applied."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 438.4956163930853. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal Ratio (YoY Scale Factor) for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Compute swly_target_date = target_end_date - 364 days. Find the row in history
     closest to swly_target_date within ±7 days. If found, swly_target = its admissions.
  2. For each of the last min(4, n) observations, compute its swly_date = obs_date - 364 days.
     Find the closest row in history within ±7 days. If found and that row's admissions > 0,
     record ratio = obs_admissions / swly_admissions.
  3. If swly_target is not None and at least 2 valid ratios exist:
     scale = median(ratios); forecast = swly_target * scale.
  4. If swly_target is not None but fewer than 2 valid ratios:
     forecast = swly_target.
  5. If swly_target is None: fall back to 4-week linear trend extrapolation
     (fit y=a+bx on last min(4,n) points, extrapolate to target_end_date, clamp ≥0).
  6. Clamp final forecast to ≥ 0.

Applicability:
  - In short-lag regimes (recent observations available), the YoY ratio captures
    year-over-year intensity shifts directly. If the current season is running at
    63% of last year's pace, the target week should also be at ~63% of its SWLY.
  - In long-lag regimes (spring-to-winter gap), recent observations are in a different
    season, so their SWLY counterparts may not exist or may be in the same season
    (spring-to-spring), giving a stable ratio.
  - When fewer than 2 valid ratios exist (e.g., history too short for SWLY lookups),
    falls back to raw SWLY value.

Deviation from parent:
  - Replaces the additive 50/50 blend (0.5*SWLY + 0.5*trend) with a multiplicative
    seasonal ratio approach. The ratio method directly encodes the proportional
    relationship between current and prior year intensity, which is more natural
    for seasonal phenomena like influenza.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(history_dates, target_date, tolerance_days=7):
    """Find the index in history_dates closest to target_date within tolerance."""
    diffs = (history_dates - target_date).abs()
    idx = diffs.idxmin()
    if diffs.loc[idx] <= pd.Timedelta(days=tolerance_days):
        return idx
    return None


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    n = len(history)
    history_dates = history["date"]

    # Step 1: Find SWLY target value
    swly_target_date = target_end_date - pd.Timedelta(days=364)
    swly_idx = find_closest(history_dates, swly_target_date)

    if swly_idx is not None:
        swly_target = float(history["admissions"].iloc[swly_idx])
    else:
        swly_target = None

    # Step 2: Compute ratios from recent observations
    n_recent = min(4, n)
    recent = history.iloc[-n_recent:]
    ratios = []

    for i in range(n_recent):
        obs_date = recent["date"].iloc[i]
        obs_admissions = float(recent["admissions"].iloc[i])
        obs_swly_date = obs_date - pd.Timedelta(days=364)
        obs_swly_idx = find_closest(history_dates, obs_swly_date)

        if obs_swly_idx is not None:
            swly_admissions = float(history["admissions"].iloc[obs_swly_idx])
            if swly_admissions > 0:
                ratios.append(obs_admissions / swly_admissions)

    # Step 3-5: Determine forecast
    if swly_target is not None:
        if len(ratios) >= 2:
            scale = float(np.median(ratios))
            forecast = swly_target * scale
        else:
            forecast = swly_target
    else:
        # Fallback: 4-week linear trend extrapolation
        if n < 3:
            forecast = float(history["admissions"].iloc[-1])
        else:
            y = recent["admissions"].values.astype(float)
            x = np.arange(n_recent, dtype=float)

            x_mean = x.mean()
            y_mean = y.mean()
            Sxx = np.sum((x - x_mean) ** 2)
            Sxy = np.sum((x - x_mean) * (y - y_mean))

            if Sxx == 0:
                b = 0.0
                a = y_mean
            else:
                b = Sxy / Sxx
                a = y_mean - b * x_mean

            weeks_ahead = (target_end_date - recent["date"].iloc[-1]).days / 7.0
            forecast = a + b * (n_recent - 1 + weeks_ahead)

    # Step 6: Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
