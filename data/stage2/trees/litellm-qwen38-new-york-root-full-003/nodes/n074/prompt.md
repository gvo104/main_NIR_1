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

sample_id: n074. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n036-d000", "hypothesis": "When the recent epidemic is in a rising phase (as in early fall), the last observation underestimates the target 1-2 weeks ahead. Extrapolating the recent linear trend captures this momentum and should reduce MAE on the 28 short-lag origins where the epidemic is typically ascending.", "implementation_instructions": "For gap_days <= 21: (1) Take the last n = min(4, len(df)) rows. (2) Compute x = (row_date - first_row_date).days / 7.0 and y = admissions. (3) Fit a degree-1 polynomial via np.polyfit(x, y, 1) to get slope and intercept. (4) Compute x_target = (target_end_date - first_row_date).days / 7.0. (5) recent_trend = max(0.0, intercept + slope * x_target). (6) Compute adjusted_seasonal exactly as the parent does (find seasonal_analogue at target-364d within 21d, find earlier_seasonal at target-378d within 21d, adjusted = max(0, analogue + 0.5*(analogue - earlier))). (7) forecast = 0.5 * recent_trend + 0.5 * adjusted_seasonal. Fallback: if n < 2, set recent_trend = last_obs. If seasonal_analogue is None, forecast = recent_trend. If earlier_seasonal is None, adjusted_seasonal = seasonal_analogue. Clip final to >= 0. All other gap branches unchanged from parent.", "rationale": "In the short_lag case, recent values are 7, 0, 5, 7, 15, 55 showing clear acceleration. The parent's 0.5*last_obs = 27.5 component likely underweights the true target because the epidemic is still rising rapidly.", "title": "Recent trend extrapolation for short lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "Trend extrapolation from (7,15,55) over 3 weeks gives slope~24/wk; at target (2 wks beyond last obs) recent_trend~98. Forecast = 0.5*98 + 0.5*223 ≈ 160, which is greater than parent's 139."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 299.7771428571429. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Seasonal trajectory projection for short lag in weekly NY influenza hospital admissions forecasting.

Mechanism:
- Compute gap_days between last observation and target_end_date.
- If gap_days <= 21 (short lag):
  1. Find seasonal_analogue = admissions at row closest to (target_end_date - 364d) within 21 days, ties to earlier date.
  2. Find earlier_seasonal = admissions at row closest to (target_end_date - 378d) within 21 days, ties to earlier date.
  3. If earlier_seasonal found: seasonal_slope = seasonal_analogue - earlier_seasonal;
     adjusted_seasonal = max(0, seasonal_analogue + 0.5 * seasonal_slope);
     forecast = 0.5 * last_obs + 0.5 * adjusted_seasonal.
  4. If earlier_seasonal not found: forecast = 0.5 * last_obs + 0.5 * seasonal_analogue (parent behavior).
  5. If seasonal_analogue not found: forecast = last_obs.
- If 21 < gap_days <= 60: parent logic (blend recent mean with seasonal analogue).
- If 60 < gap_days <= 120: parent logic (0.7 seasonal + 0.3 recent mean).
- If gap_days > 120: off-season reset (parent logic).

Rationale: When the prior-year epidemic was rising or falling at the target week,
the single seasonal-analogue value understates or overstates the expected level 2 weeks later.
Projecting the seasonal slope forward by half a week captures this trend and should reduce
MAE on the short-lag origins where the seasonal is in a trend phase.

Control check: gap=14, seasonal_analogue=178 (2023-11-25), earlier_seasonal=88 (2023-11-11),
seasonal_slope=90, adjusted_seasonal=223, forecast=0.5*55+0.5*223=139.0.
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
        # Short lag: seasonal trajectory projection
        if len(df) < 2:
            forecast = last_obs
        else:
            # Step 1: Find seasonal analogue
            seasonal_analogue_date = target_end_date - pd.Timedelta(days=364)
            seasonal_analogue = find_closest_within(
                df, seasonal_analogue_date, max_days=21
            )

            if seasonal_analogue is None:
                forecast = last_obs
            else:
                seasonal_analogue = float(seasonal_analogue)

                # Step 2: Find earlier seasonal
                earlier_seasonal_date = target_end_date - pd.Timedelta(days=378)
                earlier_seasonal = find_closest_within(
                    df, earlier_seasonal_date, max_days=21
                )

                if earlier_seasonal is not None:
                    # Step 3: Project seasonal slope forward by half a week
                    earlier_seasonal = float(earlier_seasonal)
                    seasonal_slope = seasonal_analogue - earlier_seasonal
                    adjusted_seasonal = max(
                        0.0, seasonal_analogue + 0.5 * seasonal_slope
                    )
                    forecast = 0.5 * last_obs + 0.5 * adjusted_seasonal
                else:
                    # Step 4: Parent behavior when earlier_seasonal not found
                    forecast = 0.5 * last_obs + 0.5 * seasonal_analogue
    elif gap_days <= 60:
        # Medium lag: parent logic
        analogue_date = target_end_date - pd.Timedelta(days=364)
        seasonal_analogue_target = find_closest_within(df, analogue_date, max_days=21)

        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.5 * recent_mean + 0.5 * float(seasonal_analogue_target)
        else:
            forecast = recent_mean
    elif gap_days <= 120:
        # Long lag (61-120): parent logic
        analogue_date = target_end_date - pd.Timedelta(days=364)
        seasonal_analogue_target = find_closest_within(df, analogue_date, max_days=21)

        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.7 * float(seasonal_analogue_target) + 0.3 * recent_mean
        else:
            # Fallback: closest overall row
            fallback_value = find_closest_overall(df, analogue_date)
            forecast = float(fallback_value)
    else:
        # gap_days > 120: off-season reset (parent logic)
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
