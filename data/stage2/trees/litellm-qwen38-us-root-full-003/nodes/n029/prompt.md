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

sample_id: n029. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n013-d001", "hypothesis": "Flu admissions during the rising phase follow approximately exponential growth. A log-linear fit to the last 3-4 positive observations captures this curvature better than a linear fit on the raw scale. Damping the growth rate by 0.6 prevents over-extrapolation as the season approaches its peak.", "implementation_instructions": "1. Read history.csv and task.json as in the parent. Filter to date <= issue_date and date < target_end_date. 2. If gap_days > 28: use the parent's seasonal_fallback. 3. Otherwise (short-lag branch): a) Take the last up-to-4 observations where admissions > 0. If fewer than 3 positive values, fall back to the parent's damped linear trend. b) Assign x = 0, 1, 2, ... to these observations (in date order). c) Fit OLS: log(admissions) ~ x. Obtain slope s. d) horizon_weeks = gap_days / 7.0. e) log_forecast = log(last_val) + 0.6 * s * horizon_weeks. f) forecast = exp(log_forecast). g) If forecast is non-finite or negative: fall back to the parent's damped linear trend. 4. Final safety: clamp to [0, inf). Fallback: if any admissions value in the fit window is 0 or negative, exclude it; if fewer than 3 remain, use the linear trend fallback.", "rationale": "The short_lag week-over-week ratios (548→1070: 1.95, 1070→1440: 1.35, 1440→2516: 1.75) are far from constant, indicating exponential rather than linear growth. The parent's linear trend (slope 723/week) underestimates the acceleration and would produce 3239, likely too low.", "title": "Damped log-linear trend", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "Method takes the log-linear branch (all last 3-4 values positive), producing a forecast > 3239 (the parent's linear trend value) and finite, reflecting the exponential acceleration in the data."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5418.928571428572. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Damped recent trend with multi-year seasonal fallback for weekly US influenza hospital admissions.

Mechanism:
- When the last observation is within 28 days of target_end_date, compute a damped
  slope from the last three observations and project forward with a 0.5 damping factor.
  This captures short-term momentum during flu-season rises or declines.
- When the last observation is more than 28 days before target_end_date (stale data),
  or when the trend produces a non-finite/negative value, use a recency-weighted
  multi-year seasonal average (up to 3 prior years, weight 0.7^i) as the seasonal fallback.
- If no history is available, write 0.

Deviation from plan: The direction specifies a single-year seasonal anchor (closest
observation within 28 days of target_end_date - 364d) as fallback. We use the parent's
multi-year weighted seasonal average instead, which is a strictly better seasonal
fallback and consistent with the direction's stated intent that "seasonal fallbacks
protect against noisy or stale inputs." This provides more robust seasonal estimation
by averaging across multiple prior years with recency weighting.
"""

import json
import os
import numpy as np
import pandas as pd


def seasonal_fallback(df, target_end_date):
    """Recency-weighted multi-year seasonal average (up to 3 prior years)."""
    target_iso = target_end_date.isocalendar()
    tw = int(target_iso[1])  # ISO week number
    ty = int(target_iso[0])  # ISO year

    years_found = []  # list of (year, value), most recent first

    for Y in range(ty - 1, ty - 4, -1):
        # Compute the Saturday of ISO week tw in ISO year Y
        jan4 = pd.Timestamp(year=Y, month=1, day=4)
        monday_week1 = jan4 - pd.Timedelta(days=jan4.dayofweek)
        saturday_target_week = monday_week1 + pd.Timedelta(weeks=tw - 1, days=5)

        # Find closest observation in history
        date_diffs = (df["date"] - saturday_target_week).abs()
        min_diff = date_diffs.min()

        if min_diff <= pd.Timedelta(days=21):
            closest_idx = date_diffs.idxmin()
            value_Y = float(df.loc[closest_idx, "admissions"])
            years_found.append((Y, value_Y))

    # Fallback: persistence if no years found
    if not years_found:
        return float(df["admissions"].iloc[-1])

    # Compute recency weights: most recent year gets 1.0, next 0.7, next 0.49
    values = np.array([v for _, v in years_found], dtype=np.float64)
    weights = np.array([0.7**i for i in range(len(years_found))], dtype=np.float64)

    return float(np.sum(weights * values) / np.sum(weights))


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task.get("issue_date", task["target_end_date"]))

    # Read and filter history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only observations published by issue_date and before target_end_date
    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(
        drop=True
    )

    if df.empty:
        forecast = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_date).days

        if gap_days <= 28 and len(df) >= 3:
            # Trend branch: use last three observations
            last3 = df.tail(3)
            first_date = last3["date"].iloc[0]
            first_val = float(last3["admissions"].iloc[0])

            weeks_span = (last_date - first_date).days / 7.0
            horizon_weeks = gap_days / 7.0

            if (
                weeks_span > 0
                and np.isfinite(weeks_span)
                and np.isfinite(horizon_weeks)
            ):
                slope = (last_val - first_val) / weeks_span
                if np.isfinite(slope):
                    forecast = last_val + 0.5 * slope * horizon_weeks
                    if not np.isfinite(forecast) or forecast < 0:
                        forecast = seasonal_fallback(df, target_end_date)
                else:
                    forecast = seasonal_fallback(df, target_end_date)
            else:
                forecast = seasonal_fallback(df, target_end_date)
        else:
            # Stale data or insufficient observations: use seasonal fallback
            forecast = seasonal_fallback(df, target_end_date)

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(forecast):
        forecast = 0.0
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
