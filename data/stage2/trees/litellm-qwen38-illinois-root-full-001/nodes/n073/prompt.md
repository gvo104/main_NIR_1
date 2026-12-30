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

sample_id: n073. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n035-d001", "hypothesis": "Using the latest valid observation-to-previous-year-week ratio instead of the parent's 4-week mean preserves the most current seasonal-intensity signal and avoids tail-decline averaging. Expected effect: lower MAE, especially at the 161-203-day lag origins.", "implementation_instructions": "Read ./input/history.csv and ./input/task.json; parse target_end_date; sort by date and deduplicate; if empty write 0.0. target_ly=target_end_date-364 days; anchor=nearest history date to target_ly within 7 days. If anchor is None, build a complete 7-day grid from first to last, interpolate, ffill, clip at 0, fit ExponentialSmoothing(trend='add', damped_trend=True) and forecast horizon_days//7 steps; if that fails use last value or 0. Otherwise scan history from latest to earliest: ly_date=obs_date-364 days, nearest within 7 days; if found and previous-year value>0 set scale=obs/previous-year and stop. If no valid ratio, scale=1.0. forecast=anchor*scale. Clamp to 0 and replace nonfinite with 0. Write prediction.", "rationale": "Parent n035 has MAE 434.23, worse than n016's 308.50, and long_lag supplies exact rows 2024-04-27=86, 2023-04-29=19, and target anchor 2023-11-18=72.", "title": "Latest single YoY ratio seasonal naive", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"], "expected": "target_ly 2023-11-18 selects anchor 72; latest valid ratio is 86/19, so prediction equals 72*86/19 = 325.89473684210526."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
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
