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

sample_id: n072. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n035-d000", "hypothesis": "For targets within 21 days of the last released week, Holt-Winters additive seasonal uses the current level/trend and the learned 52-week seasonal phase. Expected effect: lower MAE on the 28 short-lag origins, while keeping the parent's YoY seasonal estimate for long-lag origins.", "implementation_instructions": "Read ./input/history.csv and ./input/task.json; parse target_end_date; sort by date and deduplicate; if empty write 0.0. Let last_date=max(date), horizon_days=(target_end_date-last_date).days. If horizon_days<=0, output last value. If horizon_days<=21, build a complete 7-day grid from first to last, reindex admissions, linear-interpolate missing, ffill, clip at 0; if n_obs>=105 fit ExponentialSmoothing(trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated') and take forecast(steps)[-1] with steps=horizon_days//7, otherwise fit trend='add' with damped_trend=True; if fitting fails use last value. If horizon_days>21, use the parent's multi-week YoY seasonal naive: target_ly=target_end_date-364 days, anchor nearest date within 7 days; for the last min(4,n_obs) rows compute ly_date=obs_date-364, find nearest within 7 days, keep ratio=obs/ly only when ly>0; scale=mean(kept ratios) or 1.0; forecast=anchor*scale; if anchor missing use the damped-trend fallback. Clamp to 0 and write a finite nonnegative prediction.", "rationale": "Ancestor n007 Holt-Winters has aggregate MAE 252.94, below parent n035 at 434.23, and short_lag has 111 rows ending 2024-11-09 with target 2024-11-23, a 14-day horizon.", "title": "Short-lag Holt-Winters with parent seasonal-naive fallback", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "horizon_days from 2024-11-09 to 2024-11-23 is 14 and steps=2, so the Holt-Winters branch is taken; recent inputs include 34 on 2024-11-09, 27 on 2024-11-02, and 12 on 2024-10-26, and output is finite nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 434.2256829221681. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-Week YoY Ratio Seasonal Naive for weekly Illinois influenza hospital admissions.

Mechanism:
  - Read history.csv and task.json. Parse target_end_date.
  - Sort history by date, deduplicate.
  - Compute target_last_year = target_end_date - 364 days.
  - Find ly_target: the admissions value in history closest to target_last_year (within +/-7 days).
  - For the last min(4, n_obs) observations in history, compute for each:
    - ly_date = obs_date - 364 days
    - Find closest history value within +/-7 days
    - If found and > 0, compute ratio = obs_value / ly_value
  - Compute scale = mean of all valid ratios. If no valid ratios, scale = 1.0.
  - forecast = ly_target * scale.
  - Clamp to max(0, forecast).
  - Fallback: if ly_target is not found (no row within 7 days of target_last_year),
    use Holt-Winters additive seasonal (period=52) if n_obs>=105, else damped trend.

Applicability:
  - Averaging the YoY ratio over multiple weeks reduces variance compared to the single-point
    ratio used by the parent. This is particularly beneficial when the most recent week's
    ratio is an outlier due to weekly noise or the tail of a seasonal decline.
  - For long-lag origins, the multi-week ratio better represents the overall seasonal intensity
    shift between years rather than just the instantaneous ratio at the tail.
  - For short-lag origins, it smooths out weekly noise in the ratio.

Deviation from planner:
  - None material. The implementation follows the planner's instructions directly.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def find_closest_value(history, target_date, tolerance_days=7):
    """Find the admissions value in history closest to target_date within tolerance.

    Returns None if no row is within the tolerance window.
    """
    diffs = (history["date"] - target_date).abs()
    min_diff = diffs.min()
    if min_diff <= pd.Timedelta(days=tolerance_days):
        idx = diffs.idxmin()
        return float(history.loc[idx, "admissions"])
    return None


def holt_winters_fallback(history, target_end_date):
    """Holt-Winters fallback when seasonal naive is unavailable."""
    first_date = history["date"].iloc[0]
    last_date = history["date"].iloc[-1]

    full_range = pd.date_range(start=first_date, end=last_date, freq="W-SAT")
    series = history.set_index("date")["admissions"].reindex(full_range)
    series = series.interpolate(method="linear", limit_direction="both")
    series = series.ffill()

    y = series.values.astype(float)
    n_obs = len(y)
    steps = (target_end_date - last_date).days // 7

    if steps <= 0:
        return float(y[-1])

    if n_obs >= 105:
        try:
            model = ExponentialSmoothing(
                y,
                trend="add",
                seasonal="add",
                seasonal_periods=52,
                initialization_method="estimated",
            )
            fit = model.fit()
            forecast = float(fit.forecast(steps)[-1])
        except Exception:
            model = ExponentialSmoothing(
                y, trend="add", damped_trend=True, initialization_method="estimated"
            )
            fit = model.fit()
            forecast = float(fit.forecast(steps)[-1])
    else:
        model = ExponentialSmoothing(
            y, trend="add", damped_trend=True, initialization_method="estimated"
        )
        fit = model.fit()
        forecast = float(fit.forecast(steps)[-1])

    return max(0.0, forecast)


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    # Sort by date and remove potential duplicates (keep last)
    history = (
        history.sort_values("date")
        .drop_duplicates(subset="date", keep="last")
        .reset_index(drop=True)
    )

    n_obs = len(history)

    # Compute target_last_year = target_end_date - 364 days
    target_last_year = target_end_date - pd.Timedelta(days=364)

    # Find ly_target: value from last year near the target date
    ly_target = find_closest_value(history, target_last_year, tolerance_days=7)

    if ly_target is None:
        # Fallback: history too short to cover last year's target date
        forecast = holt_winters_fallback(history, target_end_date)
    else:
        # Multi-week YoY ratio: use last min(4, n_obs) observations
        n_ratio_weeks = min(4, n_obs)
        recent = history.iloc[-n_ratio_weeks:]

        ratios = []
        for _, row in recent.iterrows():
            obs_date = row["date"]
            obs_value = float(row["admissions"])
            ly_date = obs_date - pd.Timedelta(days=364)
            ly_value = find_closest_value(history, ly_date, tolerance_days=7)
            if ly_value is not None and ly_value > 0:
                ratios.append(obs_value / ly_value)

        if ratios:
            scale = float(np.mean(ratios))
        else:
            scale = 1.0

        forecast = ly_target * scale

    # Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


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
