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

sample_id: n035. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n016-d001", "hypothesis": "During the autumn rise phase, the YoY ratio itself trends upward as the current season accelerates relative to last year. A static ratio (single or averaged) underestimates the target because it does not account for the ratio's own momentum. Fitting a linear trend to the last 4–6 available YoY ratios and projecting h weeks forward captures this acceleration, improving forecasts during the rise phase (October–November origins).", "implementation_instructions": "Read history.csv and task.json. Compute target_end_date and h = (target_end_date - last_obs_date).days / 7.0. Find S_target as nearest observation to (target_end_date - 364 days) within ±14 days (expand to ±28). For short-lag (h ≤ 4): iterate over the last min(6, len(df)) observations in reverse. For each, compute its 52-week-prior reference (obs_date - 364 days) via nearest-value search (±14 days). If found and ref > 0, record (weeks_before_target, ratio) where weeks_before_target = (target_end_date - obs_date).days / 7.0. If at least 3 valid (t, ratio) pairs exist, fit OLS linear regression ratio = a + b*t using NumPy polyfit. Project ratio_target = a + b * h (h is weeks from last obs to target, so t_target = h relative to last obs; equivalently use t values measured as weeks before target and project to t=0). Clip ratio_target to [0.3, 3.0]. prediction = S_target * ratio_target. If fewer than 3 valid pairs, fall back to the single most recent ratio (clipped to [0.3, 3.0]). For long-lag (h > 4): use S_target directly. Fallbacks: if S_target not found, use month-based mean then overall mean. Ensure prediction is finite and nonnegative.", "rationale": "The parent uses a static ratio (mean of last 3) that assumes the current-year-to-last-year relationship is constant over the forecast horizon. In the short_lag case, recent admissions are rising sharply (287→261→548→1070→1440→2516 over 6 weeks), suggesting the ratio to last year is also increasing, so a static ratio at the last observation underestimates the target 2 weeks out.", "title": "YoY ratio trend extrapolation", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "At least 3 valid YoY ratio pairs are available from recent observations (e.g., 2024-11-09/2023-11-11 ≈ 0.906, 2024-11-02 and 2024-10-26 with their respective references). A linear trend is fitted and projected 2 weeks forward to target_end_date 2024-11-23, yielding a ratio that reflects the upward trend in the rise phase, multiplied by S_target = 4387."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6759.384960624923. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Smoothed multi-observation seasonal ratio for weekly US influenza hospital admissions.

Mechanism:
- Computes the seasonal reference for the target week (target_end_date - 364 days).
- For short-lag origins (h <= 4 weeks): computes the year-over-year ratio for each of
  the last 3 observations (or fewer if history is shorter), averages them, clips to
  [0.5, 2.0], and multiplies by S_target. This reduces estimation noise compared to
  using a single observation ratio.
- For long-lag origins (h > 4 weeks): falls back to pure seasonal naive (S_target).

Applicability:
- Best for origins where the last observation is within ~4 weeks of the target
  and the last 3 observations have valid 52-week-prior references in the history.
- Handles seasonal gaps by searching ±14 days for the nearest observation to
  the computed seasonal reference date.

Fallback hierarchy:
1. If S_target not found within ±14 days, try ±28 days.
2. If still not found, use mean of observations in the same month ± 1 month.
3. If that subset is empty, use overall mean of all observations.
4. If fewer than 2 ratios available, use whatever is available (1 ratio = parent behavior).
5. If 0 ratios available, fall back to pure S_target.

Deviation from direction: None. Implemented as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_value(df, target_date, window_days=14):
    """
    Find the value in df closest to target_date within window_days.
    Returns None if no observation exists within the window.
    """
    lower = target_date - pd.Timedelta(days=window_days)
    upper = target_date + pd.Timedelta(days=window_days)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    subset = df[mask]
    if len(subset) == 0:
        return None
    diffs = (subset["date"] - target_date).abs()
    idx = diffs.idxmin()
    return float(subset.loc[idx, "admissions"])


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_value = float(df["admissions"].iloc[-1])

        h = (target_end_date - last_obs_date).days / 7.0

        # Compute S_target (seasonal reference for target week)
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        S_target = find_nearest_value(df, seasonal_target_date, window_days=14)

        if S_target is None:
            S_target = find_nearest_value(df, seasonal_target_date, window_days=28)

        if S_target is not None and S_target > 0:
            if h <= 4:
                # Short-lag: compute mean ratio over last 3 observations
                n_obs = min(3, len(df))
                ratios = []

                for i in range(1, n_obs + 1):
                    obs_date = df["date"].iloc[-i]
                    obs_value = float(df["admissions"].iloc[-i])

                    # 52-week-prior reference date
                    ref_date = obs_date - pd.Timedelta(days=364)
                    ref_value = find_nearest_value(df, ref_date, window_days=14)

                    if ref_value is not None and ref_value > 0:
                        ratio = obs_value / ref_value
                        ratios.append(ratio)

                if len(ratios) >= 2:
                    mean_ratio = float(np.mean(ratios))
                    mean_ratio = float(np.clip(mean_ratio, 0.5, 2.0))
                    prediction = S_target * mean_ratio
                elif len(ratios) == 1:
                    mean_ratio = float(np.clip(ratios[0], 0.5, 2.0))
                    prediction = S_target * mean_ratio
                else:
                    # 0 ratios: fall back to pure S_target
                    prediction = S_target
            else:
                # Long-lag: pure seasonal naive
                prediction = S_target
        else:
            # Fallback: mean of observations in same month ± 1 month as target
            target_month = target_end_date.month
            months_in_range = {
                ((target_month - 2) % 12) + 1,
                target_month,
                (target_month % 12) + 1,
            }
            month_mask = df["date"].dt.month.isin(months_in_range)
            subset = df[month_mask]
            if len(subset) > 0:
                prediction = float(subset["admissions"].mean())
            else:
                prediction = float(df["admissions"].mean())

    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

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
