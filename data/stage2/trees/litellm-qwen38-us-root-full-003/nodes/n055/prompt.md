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

sample_id: n055. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n026-d001", "hypothesis": "When the last observation is 140+ days before the target, it comes from a completely different season (e.g., April end-of-season vs November peak). The persistence value carries almost no information about the target magnitude. Reducing its weight from 0.3 to 0.1 and increasing seasonal weight from 0.7 to 0.9 should reduce bias on the 7 stale origins.", "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. Compute gap_days = (target_end_date - last_date).days. 3. Compute seasonal_val as in the parent (closest observation within 28 days of target_end_date - 364 days). 4. For gap_days > 140: if seasonal_val is not None, forecast = 0.1 * last_val + 0.9 * seasonal_val; else forecast = last_val. 5. For 91 < gap_days <= 140: keep parent logic (0.3 * last_val + 0.7 * seasonal_val). 6. For 29 <= gap_days <= 91: keep parent logic (0.5/0.5 blend). 7. For gap_days <= 28: keep parent logic (linear trend with R² threshold). 8. Fallbacks: no seasonal match → pure persistence; empty history → 0; nonfinite → clip to 0 or persistence.", "rationale": "In the long_lag case (gap=203 days), the last observation (2337, 2024-04-27) is from the tail of the April season while the target (2024-11-16) is in peak November season. The parent's 30/70 blend gives 3096, but the seasonal anchor (3422, 2023-11-18) is a much more direct estimate of the target-week magnitude. The April value is essentially uncorrelated with November admissions.", "title": "Aggressive seasonal weighting for very stale origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "Forecast should be greater than 3200 and less than 3422, specifically around 3314 (0.1*2337 + 0.9*3422), which is closer to the seasonal value than the parent's 30/70 blend of 3096."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5858.9273469387745. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Linear trend extrapolation for fresh origins with seasonal blend for stale origins.

Mechanism:
- If gap_days (target_end_date - last_obs_date) <= 28 days:
  Fit a linear regression on the last min(6, n) observations using sequential
  day_index (0, 1, 2, ...). Extrapolate to the day_index corresponding to
  target_end_date (last_index + gap_days/7). If R² >= 0.3 and the forecast is
  finite and nonnegative, use the linear extrapolation. Otherwise fall back to
  pure persistence (last observed value).
- If gap_days is 29-91: blend 50/50 between persistence and prior-year
  same-week seasonal value (closest observation within 28 days of
  target_end_date - 364 days).
- If gap_days > 91: blend 30/70 (persistence/seasonal) to weight the seasonal
  signal more when the last observation is months old.

Fallbacks:
- Fewer than 3 observations in the trend window -> persistence
- R² < 0.3 -> persistence
- Nonfinite or negative forecast -> clip to 0 or fall back to persistence
- No seasonal match found -> pure persistence
- Empty history after filtering -> prediction 0

This direction targets the parent's weakness on fresh origins: pure persistence
discards momentum. When the flu season is rising or falling sharply, a linear
fit to the last 4-6 weeks captures directional movement that persistence misses.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = task.get("issue_date")
    if issue_date is not None:
        issue_date = pd.Timestamp(issue_date)
    else:
        issue_date = target_end_date

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter: only observations published by issue_date and before target
    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(
        drop=True
    )

    # Fallback: empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    # Get last observation
    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    # Compute seasonal anchor: target_end_date minus 364 days
    seasonal_anchor = target_end_date - pd.Timedelta(days=364)

    # Find closest observation within 28 days of seasonal_anchor
    date_diffs = (df["date"] - seasonal_anchor).abs()
    min_diff = date_diffs.min()

    seasonal_val = None
    if min_diff <= pd.Timedelta(days=28):
        mask = date_diffs <= pd.Timedelta(days=28)
        candidates = df[mask].copy()
        candidates["abs_diff"] = (candidates["date"] - seasonal_anchor).abs()
        candidates = candidates.sort_values(["abs_diff", "date"])
        seasonal_val = float(candidates["admissions"].iloc[0])

    # Compute gap in days
    gap_days = (target_end_date - last_date).days

    # Main logic based on gap
    if gap_days <= 28:
        # Linear trend extrapolation for fresh origins
        n_points = min(6, len(df))
        if n_points < 3:
            forecast = last_val
        else:
            # Take the last n_points observations
            recent = df.iloc[-n_points:].reset_index(drop=True)
            y = recent["admissions"].values.astype(float)
            x = np.arange(n_points, dtype=float)  # 0, 1, 2, ..., n-1

            # Target day_index: last index + gap in weeks
            x_target = (n_points - 1) + gap_days / 7.0

            # Fit linear regression: y = a + b*x
            # Using np.polyfit (degree 1)
            coeffs = np.polyfit(x, y, 1)
            b, a = coeffs  # slope, intercept

            # Compute R²
            y_pred = a + b * x
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            if ss_tot > 0:
                r_squared = 1.0 - ss_res / ss_tot
            else:
                r_squared = 0.0

            # Extrapolate
            linear_forecast = a + b * x_target

            if (
                r_squared >= 0.3
                and np.isfinite(linear_forecast)
                and linear_forecast >= 0
            ):
                forecast = linear_forecast
            else:
                forecast = last_val

    elif gap_days <= 91:
        if seasonal_val is not None:
            forecast = 0.5 * last_val + 0.5 * seasonal_val
        else:
            forecast = last_val
    else:
        if seasonal_val is not None:
            forecast = 0.3 * last_val + 0.7 * seasonal_val
        else:
            forecast = last_val

    # Fallback: zero or missing last_val -> use seasonal when available
    if (not np.isfinite(last_val) or last_val == 0) and seasonal_val is not None:
        forecast = seasonal_val

    # Replace nonfinite values with last_val
    if not np.isfinite(forecast):
        forecast = last_val if np.isfinite(last_val) else 0.0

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
