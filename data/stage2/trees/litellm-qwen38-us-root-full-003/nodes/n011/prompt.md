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

sample_id: n011. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n004-d001", "hypothesis": "Season-to-season magnitude in US influenza admissions varies. By comparing the current season's observed peak (or a fixed reference window) to the prior year's same-period peak, a scale factor can be derived and applied to the annual analogue, correcting for inter-seasonal magnitude differences that the parent's unadjusted analogue ignores.", "implementation_instructions": "1. Read task.json for target_end_date; read history.csv and sort by date.\n2. Compute lag_days. If lag_days > 100 (long-lag branch):\n   a. Compute the annual analogue: find the observation closest to (target_end_date - 364 days). Call this 'analogue'.\n   b. Identify the current season's reference peak: find the maximum admissions value in the most recent 26 weeks of history (or the full current season if shorter). Call this 'current_peak'.\n   c. Identify the prior year's reference peak: find the maximum admissions value in the 26-week window centered on (current_peak_date - 364 days). Call this 'prior_peak'.\n   d. If prior_peak > 0, compute scale = current_peak / prior_peak. Clip scale to [0.5, 2.0] to avoid extreme adjustments.\n   e. scaled_analogue = analogue * scale.\n   f. Blend with a small persistence weight: forecast = 0.2 * persistence + 0.8 * scaled_analogue.\n3. If lag_days <= 100, retain the parent's short-lag or mid-lag logic.\n4. Fallbacks: if prior_peak is 0 or unavailable (insufficient history), set scale = 1.0 (reduces to parent's behaviour). If history has 0 rows, output 0.0. Ensure output is finite and nonnegative.\n5. Write to ./working/prediction.json.", "rationale": "In the long_lag fixed input, the 2024 spring peak is ~5911 (2024-03-23) while the 2023 autumn value at the analogue date is 3422 (2023-11-18). The 2023 spring peak is also in the history (83 rows cover 2022-10-01 to 2024-04-27). If the 2024 spring exceeds the 2023 spring, the raw analogue of 3422 likely underestimates the 2024 autumn level, and a scale factor > 1 would improve the forecast.", "title": "Cross-season scale factor for long-lag forecast", "check": {"case_id": "long_lag", "observation_dates": ["2024-03-23", "2024-04-27"], "expected": "If the 2024 spring peak (5911 at 2024-03-23) exceeds the 2023 spring peak found in history, then scale > 1 and forecast > 3422 (the raw annual analogue at 2023-11-18)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6257.119771428572. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-adaptive persistence-analogue blend for weekly US influenza hospital admissions.

Mechanism:
  - For short-lag origins (lag_days <= 28), the last observed value (persistence)
    is the strongest 1-week-ahead predictor, so we use it exclusively.
  - For long-lag origins (lag_days > 178), the annual analogue (value at
    target_end_date - 364 days) is more informative than a stale observation,
    so we weight it heavily (w_p = 0.2).
  - In between (28 < lag_days <= 178), we linearly interpolate the persistence
    weight from 1.0 down to 0.2.

  forecast = w_p * persistence + (1 - w_p) * annual_analogue

This addresses the parent's weakness: the parent used a pure annual analogue
for all origins, which underperforms persistence on the 28 short-lag origins
where the last observation is only 14 days stale.

Fallbacks:
  - If history has 0 rows, prediction is 0.0.
  - If annual analogue cannot be computed (insufficient history), set
    annual = persistence so the forecast equals persistence regardless of weight.
"""

import json
import os
import math
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Edge case: no history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Persistence: last observed value
    persistence = float(df["admissions"].iloc[-1])
    last_obs_date = df["date"].iloc[-1]

    # Compute lag in days
    lag_days = (target_end_date - last_obs_date).days

    # Compute annual analogue
    anchor = target_end_date - pd.Timedelta(days=364)

    if len(df) >= 53:
        # Main mechanism: find observation closest to anchor date
        date_diffs = (df["date"] - anchor).abs()
        closest_idx = date_diffs.idxmin()
        annual = float(df.loc[closest_idx, "admissions"])
    else:
        # Fallback for short history: match by ISO week-of-year
        target_iso = target_end_date.isocalendar()
        target_week = int(target_iso[1])
        target_year = int(target_iso[0])

        iso_cal = df["date"].dt.isocalendar()
        df["_iso_week"] = iso_cal["week"].astype(int)
        df["_iso_year"] = iso_cal["year"].astype(int)

        candidates = df[
            (df["_iso_week"] == target_week) & (df["_iso_year"] != target_year)
        ]

        if len(candidates) > 0:
            candidates = candidates.sort_values("date", ascending=False)
            annual = float(candidates.iloc[0]["admissions"])
        else:
            # Last resort: closest to anchor regardless
            date_diffs = (df["date"] - anchor).abs()
            closest_idx = date_diffs.idxmin()
            annual = float(df.loc[closest_idx, "admissions"])

    # If annual is somehow not finite, fall back to persistence
    if not math.isfinite(annual):
        annual = persistence

    # Compute lag-dependent weight for persistence
    if lag_days <= 28:
        w_p = 1.0
    elif lag_days <= 178:
        w_p = 1.0 - (lag_days - 28) / 150.0 * 0.8
    else:
        w_p = 0.2

    # Ensure weight is in [0, 1]
    w_p = max(0.0, min(1.0, w_p))

    # Blend
    forecast = w_p * persistence + (1.0 - w_p) * annual

    # Ensure nonnegative and finite
    forecast = max(0.0, forecast)
    if not math.isfinite(forecast):
        forecast = persistence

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
