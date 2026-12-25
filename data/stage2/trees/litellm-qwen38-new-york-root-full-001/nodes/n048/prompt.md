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

sample_id: n048. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n023-d000", "hypothesis": "During rapid season onset or decline, the year-over-year ratio itself changes over time. Fitting a linear trend to the ratio series (value_i / last_year_value_i) and projecting it forward captures both seasonal shape and evolving inter-seasonal intensity, outperforming the fixed 50/50 blend of raw level trend and single-point seasonal ratio. Expected benefit: lower MAE on the 28 short-lag origins where trend and seasonal ratio disagree.", "implementation_instructions": "Load history.csv and task.json. Compute gap_days = (target_end_date - last_date).days. If gap_days <= 28: (1) k = min(6, n). For each of the last k observations at date d_i, find the observation closest to d_i - 364 days; call its value ly_i. (2) Compute ratio_i = value_i / ly_i for each i where ly_i > 0. (3) If at least 3 valid ratios exist: fit a linear trend (OLS on x=0..m-1 where m is count of valid ratios) to the valid ratios. Project the ratio forward by gap_days/7.0 steps from the last valid ratio's x-position. Let projected_ratio be the result. (4) seasonal_val = value of observation closest to (target_end_date - 364 days). (5) prediction = projected_ratio * seasonal_val. (6) Fallback: if fewer than 3 valid ratios, use the parent's exact short-lag logic (seasonal ratio + 6-point trend blend). If gap_days > 28: use the parent's peak-ratio long-lag logic unchanged. Clamp prediction to max(0, prediction). If NaN/Inf, fall back to seasonal naive (value closest to target_end_date - 364 days). Required inputs: history.csv (date, admissions), task.json (target_end_date). No additional packages beyond numpy, pandas, json, os.", "rationale": "The parent blends a raw linear trend (on absolute levels) with a single-point seasonal ratio at 50/50. The raw trend extrapolates absolute levels 2 steps forward, which can overshoot or undershoot when the level is changing rapidly (e.g., 7→55 in 5 weeks). A trend on the ratio series directly models how this year's intensity relative to last year is changing, which is the quantity that actually determines the forecast when multiplied by last year's target value.", "title": "Trend on year-over-year ratios for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "The year-over-year ratios for these dates should show an increasing trend (admissions rising from 7 to 55 while last-year values are moderate), so the projected ratio at the target should exceed 1, yielding a forecast above the seasonal naive value (~178 from 2023-11-25)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 276.1694325423109. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Peak-ratio seasonal scaling for long-lag forecast of weekly NY influenza admissions.

Mechanism:
  - If gap_days <= 28 (short-lag branch): same as parent (seasonal ratio + 6-point linear
    trend, 50/50 blend).
  - If gap_days > 28 (long-lag branch):
    1. seasonal_naive: observation closest to target_end_date - 364 days.
    2. this_year_window: last min(40, n) observations.
    3. last_year_window: min(40, n-40) observations immediately preceding this_year_window.
    4. peak_ratio = this_year_peak / last_year_peak (if last_year_peak > 0 and n >= 40).
    5. prediction = seasonal_naive * peak_ratio.
    6. Fallback: if last_year_peak == 0 or n < 40, use seasonal_naive directly.
  - Final clamp: max(0, prediction).
  - NaN/Inf guard: fall back to seasonal_naive.

Applicability:
  - Long gaps: The last observation is from the tail of the current flu season and the target
    falls in the early period of the next season. Scaling the seasonal naive by the ratio of
    this year's seasonal peak to last year's seasonal peak accounts for inter-seasonal
    intensity differences, reducing error when seasons differ in magnitude.
  - Short gaps: The seasonal ratio captures proportional year-over-year shape, while the
    linear trend captures recent momentum.

Deviation from plan: None. The implementation follows the direction exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # --- Short-lag branch: seasonal ratio + trend blend (same as parent) ---
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs_seasonal = (df["date"] - target_last_year).abs()
        idx_seasonal = diffs_seasonal.idxmin()
        seasonal_val = float(df["admissions"].iloc[idx_seasonal])

        last_obs_last_year = last_date - pd.Timedelta(days=364)
        diffs_recent = (df["date"] - last_obs_last_year).abs()
        idx_recent = diffs_recent.idxmin()
        recent_last_year = float(df["admissions"].iloc[idx_recent])

        if recent_last_year > 0:
            ratio = last_val / recent_last_year
            seasonal_ratio_pred = seasonal_val * ratio
        else:
            seasonal_ratio_pred = last_val

        n = len(df)
        if n >= 3:
            k = min(6, n)
            recent = df["admissions"].iloc[-k:].values.astype(float)
            x = np.arange(k, dtype=float)

            x_mean = x.mean()
            y_mean = recent.mean()
            Sxx = np.sum((x - x_mean) ** 2)
            Sxy = np.sum((x - x_mean) * (recent - y_mean))

            if Sxx > 0:
                slope = Sxy / Sxx
                intercept = y_mean - slope * x_mean
                target_idx = (k - 1) + gap_days / 7.0
                trend_pred = intercept + slope * target_idx
            else:
                trend_pred = recent[-1]

            trend_pred = max(0.0, trend_pred)
            prediction = 0.5 * seasonal_ratio_pred + 0.5 * trend_pred
        else:
            prediction = seasonal_ratio_pred
    else:
        # --- Long-lag branch: peak-ratio seasonal scaling ---
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        seasonal_naive = float(df["admissions"].iloc[idx])

        n = len(df)
        if n >= 40:
            this_year_size = min(40, n)
            this_year_window = (
                df["admissions"].iloc[-this_year_size:].values.astype(float)
            )
            this_year_peak = float(np.max(this_year_window))

            # last_year_window: min(40, n - 40) observations immediately preceding this_year_window
            ly_size = min(40, n - 40)
            this_year_start = n - this_year_size
            last_year_window = (
                df["admissions"]
                .iloc[this_year_start - ly_size : this_year_start]
                .values.astype(float)
            )
            last_year_peak = float(np.max(last_year_window))

            if last_year_peak > 0:
                peak_ratio = this_year_peak / last_year_peak
                prediction = seasonal_naive * peak_ratio
            else:
                prediction = seasonal_naive
        else:
            # n < 40: skip ratio, use seasonal_naive directly
            prediction = seasonal_naive

    prediction = max(0.0, prediction)

    # Guard against NaN/Inf
    if not np.isfinite(prediction):
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        prediction = max(0.0, float(df["admissions"].iloc[idx]))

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
