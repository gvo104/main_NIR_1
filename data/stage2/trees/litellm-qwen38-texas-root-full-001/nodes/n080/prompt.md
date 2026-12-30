# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n080. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n039-d000", "hypothesis": "Averaging the year-over-year intensity ratio over the last 3 weeks where both current and prior-year data are available reduces single-week noise in the ratio estimate, producing a more stable multiplicative seasonal adjustment. Expected benefit: lower MAE on the 28 short-lag origins by reducing variance from anomalous individual weeks, particularly in early-season weeks when absolute values are small and ratio noise is high.", "implementation_instructions": "1. Read task.json for target_end_date; read history.csv, sort by date. 2. Compute target_lag_days = (target_end_date - last_observed_date).days. 3. Compute target_last_year = target_end_date - 364 days; find seasonal_target via ±7-day lookup. 4. If target_lag_days <= 42 (short-lag branch): for each of the last 3 rows in history, compute the prior-year date (row_date - 364 days) and look up admissions within ±7 days. Collect all valid (current, prior) pairs where prior > 0. Compute smoothed_ratio = mean(current_i / prior_i) over valid pairs. If at least 1 valid pair exists: prediction = seasonal_target * smoothed_ratio. If no valid pairs: fall back to parent logic (last_obs * seasonal_target / seasonal_recent, or seasonal_target if seasonal_recent is None or 0). 5. If target_lag_days > 42: use parent's long-lag logic unchanged (peak ratio scaling). 6. Clamp to max(0, prediction), ensure finite. Fallback: if fewer than 1 valid pair in the 3-week window, fall back to single-point ratio (parent behavior). If seasonal_target is None, fall back to last_observed_value.", "rationale": "The parent uses a single-point ratio (last_obs / seasonal_recent) which is sensitive to one week's noise. In the short_lag case, recent values are 46, 63, 95, 182 — a rapidly changing series where a single week's deviation can significantly shift the ratio. Smoothing over 3 weeks where both years have data provides a more robust intensity estimate.", "title": "Smoothed YoY Ratio for Short-Lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-11"], "expected": "Method finds at least 2 valid YoY ratio pairs in the 3-week smoothing window (2024-11-09 vs 2023-11-11=427 is one confirmed pair); smoothed ratio is positive and < 1.0 (current Nov 2024 values are well below Nov 2023); prediction is positive and finite."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 328.3589189027203. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Season Intensity Scaling for Long-Lag forecast for weekly Texas influenza hospital admissions.

Mechanism:
  1. Read task.json for target_end_date. Read history.csv, sort by date.
  2. Compute target_lag_days = (target_end_date - last_observed_date).days.
  3. Compute target_last_year = target_end_date - 364 days; find admissions near that date (±7 days) → seasonal_target.
  4. If seasonal_target is None: forecast = last_observed_value (or 0 if empty).
  5. If target_lag_days <= 42: use the parent's multiplicative ratio logic
     (last_obs * seasonal_target / seasonal_recent, fallback to seasonal_target).
  6. If target_lag_days > 42 (long-lag branch): assign each row a flu_year = year if month>=10
     else year-1. Identify the two most recent flu years present in the data. Compute
     peak_current = max admissions in the most recent flu year; peak_prev = max admissions
     in the prior flu year. If peak_prev > 0: forecast = seasonal_target * (peak_current / peak_prev).
     Else: forecast = seasonal_target.
  7. Clamp to max(0, forecast), ensure finite.
  Fallbacks: if either season's rows are missing (no rows in that flu year), fall back to
  seasonal_target. If peak_prev = 0, fall back to seasonal_target.

Rationale:
  For long-lag origins (161-203 days), the parent uses pure seasonal naive (last year's
  same-week value). Scaling that value by the ratio of the current season's peak to the
  previous season's peak captures the year-over-year intensity shift, reducing systematic
  bias when one season is markedly stronger or weaker than the other.

Control input trace:
  target_end_date = 2024-11-16
  last_observed_date = 2024-04-27, last_observed_value = 150
  target_lag_days = 203
  target_last_year = 2024-11-16 - 364 = 2023-11-18, seasonal_target = 373
  Since 203 > 42, long-lag branch:
    Flu year assignment: month >= 10 → same year, else year-1
    Data spans 2022-10-01 to 2024-04-27
    Flu year 2022: Oct 2022 – Sep 2023
    Flu year 2023: Oct 2023 – Apr 2024 (partial)
    Two most recent flu years: 2023 and 2022
    peak_current = max admissions in flu year 2023
    peak_prev = max admissions in flu year 2022
    forecast = 373 * (peak_current / peak_prev)
    Result is positive and finite.
"""

import json
import math
import os

import pandas as pd


def find_admissions_near_date(df, target_date, max_days=7):
    """Find admissions for a date matching exactly or within max_days. Returns None if not found."""
    mask_exact = df["date"] == target_date
    if mask_exact.any():
        return float(df.loc[mask_exact, "admissions"].iloc[0])

    diff = (df["date"] - target_date).abs()
    mask_close = diff <= pd.Timedelta(days=max_days)
    if mask_close.any():
        idx_close = diff[mask_close].idxmin()
        return float(df.loc[idx_close, "admissions"])

    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_observed_date = df.iloc[-1]["date"]
        last_observed_value = float(df.iloc[-1]["admissions"])
        target_lag_days = (target_end_date - last_observed_date).days

        # Find seasonal_target (last year's value at target week)
        target_last_year = target_end_date - pd.Timedelta(days=364)
        seasonal_target = find_admissions_near_date(df, target_last_year)

        if seasonal_target is None:
            # Fallback: use last observed value
            prediction = last_observed_value
        elif target_lag_days <= 42:
            # Short-lag: parent's multiplicative seasonal ratio
            recent_last_year = last_observed_date - pd.Timedelta(days=364)
            seasonal_recent = find_admissions_near_date(df, recent_last_year)

            if seasonal_recent is not None and seasonal_recent > 0:
                prediction = last_observed_value * (seasonal_target / seasonal_recent)
            else:
                prediction = seasonal_target
        else:
            # Long-lag: season intensity scaling via peak ratio
            # Assign flu_year: year if month >= 10 else year - 1
            df_work = df.copy()
            df_work["flu_year"] = df_work["date"].apply(
                lambda d: d.year if d.month >= 10 else d.year - 1
            )

            # Get unique flu years present, sorted ascending
            flu_years = sorted(df_work["flu_year"].unique())

            if len(flu_years) >= 2:
                current_flu_year = flu_years[-1]
                prev_flu_year = flu_years[-2]

                peak_current = float(
                    df_work.loc[
                        df_work["flu_year"] == current_flu_year, "admissions"
                    ].max()
                )
                peak_prev = float(
                    df_work.loc[
                        df_work["flu_year"] == prev_flu_year, "admissions"
                    ].max()
                )

                if peak_prev > 0:
                    prediction = seasonal_target * (peak_current / peak_prev)
                else:
                    prediction = seasonal_target
            else:
                # Not enough flu years to compute ratio; fall back to seasonal naive
                prediction = seasonal_target

    # Safety: ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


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
