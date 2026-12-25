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

sample_id: n052. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n025-d000", "hypothesis": "The peak-to-peak ratio is a more stable indicator of season-to-season magnitude than the tail-of-season damped ratio. Peaks are less sensitive to the exact timing of the season's end, so the scale factor derived from them should produce lower MAE on the 7 long-lag origins, recovering the ~236 MAE improvement seen in n011 over n025.", "implementation_instructions": "For long-lag origins (lag_days > 100): (1) current_peak = max of admissions in the last min(26, len(df)) rows. (2) current_peak_date = date of that max. (3) prior_center = current_peak_date - 364 days. (4) prior_peak = max of admissions where date is within ±91 days of prior_center; if no rows in window, prior_peak = 0. (5) If prior_peak > 0: scale = current_peak / prior_peak, clipped to [0.5, 2.0]. Else scale = 1.0. (6) annual = observation closest to (target_end_date - 364 days). (7) forecast = 0.2 * persistence + 0.8 * (annual * scale). For short-lag origins (lag_days <= 100), retain the parent's existing logic unchanged. Fallbacks: if history has 0 rows, output 0.0; if annual is not finite, use persistence; ensure output is finite and nonnegative.", "rationale": "n011 (peak-based scale, MAE 6187.42) outperformed n025 (damped ratio, MAE 6423.03). The damped ratio uses tail-of-season values (e.g., 2337/909≈2.57, damped to 1.60) which overestimate the true seasonal scale because the current season is at its tail while the prior year's same calendar date was near its peak. The peak ratio better captures the overall season-to-season magnitude difference.", "title": "Restore peak-based scale factor for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-03-23", "2023-11-18"], "expected": "The peak of the last 26 weeks (which includes 2024-03-23 with 5911) is used as current_peak. The prior window centered at (peak_date - 364d) includes 2023-04-29 (909). scale = current_peak/prior_peak clipped to [0.5,2.0]. annual = 3422 (from 2023-11-18). forecast = 0.2*2337 + 0.8*(3422*scale), which differs from the parent's damped-ratio forecast."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6423.032133493442. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Long-lag damped ratio seasonal transfer for weekly US influenza hospital admissions.

Mechanism:
  - For short-lag origins (lag_days <= 100), retains the parent's lag-adaptive
    persistence-analogue blend.
  - For long-lag origins (lag_days > 100), computes a damped ratio scale factor:
    1. prior_ref: observation closest to (last_obs_date - 364 days).
    2. If prior_ref > 0 and within 21 days: ratio = persistence / prior_ref;
       damped = sqrt(ratio).
    3. annual: observation closest to (target_end_date - 364 days).
    4. ratio_forecast = damped * annual.
    5. forecast = 0.3 * persistence + 0.7 * ratio_forecast.

  Fallbacks:
    - If prior_ref is 0 or no observation within 21 days of the prior anchor,
      falls back to the parent's peak-based scale factor (clipped to [0.5, 2.0]).
    - If history has 0 rows, output 0.0.
    - Ensure output is finite and nonnegative.

  Rationale: Tail-of-season ratios (e.g., 2337/909 ≈ 2.57) overestimate the
  true seasonal scale (peak ratio ≈ 1.35). The sqrt damping (≈1.60) provides
  a more conservative and robust estimate than the raw ratio or peak-to-peak
  comparison.

  Deviation from plan: None. The implementation follows the selected direction
  exactly, using calendar dates for all lookups.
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

    # Compute annual analogue: observation closest to (target_end_date - 364 days)
    anchor = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - anchor).abs()
    closest_idx = date_diffs.idxmin()
    annual = float(df.loc[closest_idx, "admissions"])

    if not math.isfinite(annual):
        annual = persistence

    if lag_days <= 100:
        # Parent's short-lag / mid-lag logic
        if lag_days <= 28:
            w_p = 1.0
        elif lag_days <= 178:
            w_p = 1.0 - (lag_days - 28) / 150.0 * 0.8
        else:
            w_p = 0.2
        w_p = max(0.0, min(1.0, w_p))
        forecast = w_p * persistence + (1.0 - w_p) * annual
    else:
        # Long-lag branch: damped ratio seasonal transfer
        # Step 1: Find prior_ref = observation closest to (last_obs_date - 364 days)
        prior_anchor = last_obs_date - pd.Timedelta(days=364)
        prior_diffs = (df["date"] - prior_anchor).abs()
        prior_closest_idx = prior_diffs.idxmin()
        prior_ref = float(df.loc[prior_closest_idx, "admissions"])
        prior_ref_date = df.loc[prior_closest_idx, "date"]
        prior_ref_gap = abs((prior_ref_date - prior_anchor).days)

        # Step 2: Compute damped ratio
        if prior_ref > 0 and prior_ref_gap <= 21:
            ratio = persistence / prior_ref
            damped = math.sqrt(ratio)
        else:
            # Fallback: use parent's peak-based scale factor
            damped = None

        if damped is not None:
            # Main mechanism: ratio_forecast = damped * annual
            ratio_forecast = damped * annual
            forecast = 0.3 * persistence + 0.7 * ratio_forecast
        else:
            # Fallback to parent's peak-based scale factor
            n_recent = min(26, len(df))
            recent_df = df.iloc[-n_recent:]
            current_peak = float(recent_df["admissions"].max())
            current_peak_idx = recent_df["admissions"].idxmax()
            current_peak_date = df.loc[current_peak_idx, "date"]

            prior_center = current_peak_date - pd.Timedelta(days=364)
            window_start = prior_center - pd.Timedelta(days=91)
            window_end = prior_center + pd.Timedelta(days=91)

            prior_mask = (df["date"] >= window_start) & (df["date"] <= window_end)
            prior_df = df[prior_mask]

            if len(prior_df) > 0:
                prior_peak = float(prior_df["admissions"].max())
                if prior_peak > 0:
                    scale = current_peak / prior_peak
                    scale = max(0.5, min(2.0, scale))
                else:
                    scale = 1.0
            else:
                scale = 1.0

            scaled_analogue = annual * scale
            forecast = 0.2 * persistence + 0.8 * scaled_analogue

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
