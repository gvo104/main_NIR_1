# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n076. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n037-d000", "hypothesis": "For gap<=21, the parent uses only the last observation and one prior-year week. When the current week is below the prior-year analogue (ratio<0.5) and the latest week is rising, a small bounded momentum term should reduce underprediction during early-season acceleration; when the ratio is high and the week is falling, a symmetric bounded downward term should reduce overprediction. All other short-lag behavior and all longer-lag branches remain the parent behavior.", "implementation_instructions": "Modify only the gap_days <= 21 branch of the parent program. Read ./input/task.json and ./input/history.csv, sort by date, and if history is empty write 0. Compute last_date, last_obs, and gap_days as in the parent. Find seasonal_analogue as the admissions row closest to target_end_date - 364 days within 21 days; break ties by earlier date. If seasonal_analogue is missing or 0, forecast = last_obs and skip adjustment. Otherwise compute ratio = last_obs / seasonal_analogue. Use the parent weights: 0.4 if ratio < 0.5, 0.6 if ratio > 2.0, else 0.5. Compute base_forecast = weight * last_obs + (1-weight) * seasonal_analogue. Let previous_obs be the admissions value in the previous row; if there is no previous row, set previous_obs = last_obs. Compute momentum = last_obs - previous_obs. If ratio < 0.5 and momentum > 0, add adj = 0.25 * min(momentum, last_obs). Else if ratio > 2.0 and momentum < 0, add adj = 0.25 * min(-momentum, last_obs), which is negative. Else adj = 0. forecast = max(0, base_forecast + adj). If any computed quantity is non-finite, fall back to base_forecast if finite, else last_obs if finite, else 0. Leave the 21<gap<=60, 60<gap<=120, and gap>120 branches unchanged. The method is deterministic and uses only released rows.", "rationale": "The short_lag fixed input shows a visible catch-up signal: 2024-11-02 is 15 and 2024-11-09 is 55, while the prior-year target analogue is 2023-11-25 at 178, giving 55/178<0.5 with a positive 40-admission week-over-week change that the parent discards.", "title": "Short-lag bounded momentum correction", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"], "expected": "gap=14 enters the short branch; analogue=178, last=55, ratio<0.5, momentum=55-15=40, so prediction=0.4*55+0.6*178+0.25*40=138.8."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 271.8642857142857. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Ratio-adaptive blend weight for short lag in weekly NY influenza hospital admissions forecasting.

Mechanism:
- Compute gap_days between last observation and target_end_date.
- If gap_days <= 21: Use ratio-adaptive blend weight.
  (1) Find seasonal_analogue (closest row to target_end_date - 364d within 21 days).
      If not found or is 0, forecast = last_obs.
  (2) Compute ratio = last_obs / seasonal_analogue.
  (3) Determine weight_recent:
      - ratio < 0.5 → weight_recent = 0.4 (epidemic likely shifted later, trust seasonal more)
      - ratio > 2.0 → weight_recent = 0.6 (current level much higher, trust recent more)
      - else        → weight_recent = 0.5 (balanced)
  (4) forecast = weight_recent * last_obs + (1 - weight_recent) * seasonal_analogue.
- If gap_days > 21: retain parent logic unchanged (medium/long branches and off-season reset).

Rationale: When last_obs is much lower than the seasonal analogue (ratio < 0.5), the epidemic
is likely shifted later in the season and the seasonal analogue is a better predictor of the
target than the current low level. Shifting blend weight toward the seasonal in this regime
should reduce underprediction on short-lag origins during early-season catch-up phases.

Control check: gap=14 <= 21 triggers ratio-adaptive branch.
  last_obs = 55 (2024-11-09), seasonal_analogue = 178 (2023-11-25)
  ratio = 55/178 ≈ 0.31 < 0.5, weight_recent = 0.4
  forecast = 0.4*55 + 0.6*178 = 22 + 106.8 = 128.8
"""

import json
import os
import pandas as pd
import numpy as np


def find_closest_within(df, target_date, max_days=21):
    """Find the row closest to target_date within max_days. Ties broken by earlier date.
    Returns the admissions value or None if no row is within range."""
    diffs = (df["date"] - target_date).abs()
    mask = diffs <= pd.Timedelta(days=max_days)
    if not mask.any():
        return None
    min_diff = diffs[mask].min()
    candidates = df[mask & (diffs == min_diff)]
    return candidates.sort_values("date").iloc[0]["admissions"]


def find_closest_overall(df, target_date):
    """Find the row closest to target_date without distance constraint. Ties broken by earlier date."""
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    candidates = df[diffs == min_diff]
    return candidates.sort_values("date").iloc[0]["admissions"]


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Handle empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])
    gap_days = (target_end_date - last_date).days

    target_value = None  # For NaN safety fallback

    if gap_days <= 21:
        # Ratio-adaptive blend weight (new direction)
        analogue_date = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - analogue_date).abs()
        idx = diffs.idxmin()
        min_diff = diffs.loc[idx]

        if min_diff <= pd.Timedelta(days=21):
            seasonal_analogue = float(df["admissions"].iloc[idx])
        else:
            seasonal_analogue = None

        if seasonal_analogue is None or seasonal_analogue == 0:
            forecast = last_obs
        else:
            ratio = last_obs / seasonal_analogue
            if ratio < 0.5:
                weight_recent = 0.4
            elif ratio > 2.0:
                weight_recent = 0.6
            else:
                weight_recent = 0.5
            forecast = (
                weight_recent * last_obs + (1.0 - weight_recent) * seasonal_analogue
            )

    elif gap_days <= 60:
        # Parent medium branch unchanged
        analogue_date = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - analogue_date).abs()
        idx = diffs.idxmin()
        min_diff = diffs.loc[idx]

        if min_diff <= pd.Timedelta(days=21):
            seasonal_analogue_target = float(df["admissions"].iloc[idx])
        else:
            seasonal_analogue_target = None

        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.5 * recent_mean + 0.5 * seasonal_analogue_target
        else:
            forecast = recent_mean

    elif gap_days <= 120:
        # Parent long branch unchanged
        analogue_date = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - analogue_date).abs()
        idx = diffs.idxmin()
        min_diff = diffs.loc[idx]

        if min_diff <= pd.Timedelta(days=21):
            seasonal_analogue_target = float(df["admissions"].iloc[idx])
        else:
            seasonal_analogue_target = None

        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.7 * seasonal_analogue_target + 0.3 * recent_mean
        else:
            forecast = float(df["admissions"].iloc[idx])

    else:
        # gap_days > 120: off-season reset (parent logic unchanged)
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        base_analogue_date = last_date - pd.Timedelta(days=364)

        target_value = find_closest_within(df, target_analogue_date, max_days=21)
        base_value = find_closest_within(df, base_analogue_date, max_days=21)

        if target_value is not None:
            if base_value is not None:
                forecast = 0.85 * float(target_value) + 0.15 * float(base_value)
            else:
                forecast = 0.95 * float(target_value) + 0.05 * last_obs
        else:
            # Fallback: closest overall row to target_end_date - 364d
            fallback_value = find_closest_overall(df, target_analogue_date)
            if fallback_value is not None:
                forecast = float(fallback_value)
            else:
                n = min(3, len(df))
                forecast = float(df["admissions"].iloc[-n:].mean())

    # Ensure finite: if NaN, use target_value if available, else 0
    if not np.isfinite(forecast):
        if target_value is not None and np.isfinite(float(target_value)):
            forecast = float(target_value)
        else:
            forecast = 0.0

    # Clip to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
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
