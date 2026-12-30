# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n065. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n031-d001", "hypothesis": "During the rising phase of the flu season, the last observed value (2 weeks prior) underestimates the target because the epidemic is accelerating week-over-week. Scaling the target's annual analogue by the ratio of the last value to its own annual analogue captures both the seasonal level and the current year's relative intensity, producing a forecast that adapts to the epidemic trajectory rather than assuming flat levels.", "implementation_instructions": "Read history.csv and task.json. Compute gap = (target_end_date - last_date).days. If gap > 60: use the parent's long-lag logic (single-point nearest analogue, 0.3/0.7 blend). If gap <= 60: (1) last_analogue_center = last_date - 364 days; find nearest history row within 21 days → last_analogue_val. (2) target_analogue_center = target_end_date - 364 days; find nearest history row within 21 days → target_analogue_val. (3) If last_analogue_val >= 10 and both analogues found: ratio = last_value / last_analogue_val; if 0.2 <= ratio <= 5.0, prediction = target_analogue_val * ratio; else prediction = last_value. (4) If either analogue not found or last_analogue_val < 10: prediction = last_value (pure persistence fallback). (5) Clamp to >= 0. No new inputs beyond history.csv and task.json.", "rationale": "In the short_lag case, the last value (347 on 2024-11-09) is 75% of the previous year's same period (462 on 2023-11-11), yet the target week corresponds to 701 in the previous year (2023-11-25). Pure persistence (347) ignores the seasonal acceleration and likely underestimates the target. The ratio approach yields 701*0.751≈526, which better reflects the rising trajectory.", "title": "YoY ratio-scaled seasonal forecast for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "gap=14 <= 60 branch; last_analogue_centre=2023-11-08, nearest is 2023-11-11 (462, 3 days); target_analogue_centre=2023-11-24, nearest is 2023-11-25 (701, 1 day); ratio=347/462≈0.751; prediction≈526.5"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 411.05384615384617. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Peak-season window average analogue for weekly Florida influenza hospital
admissions forecasting.

Mechanism:
- If the gap between the last observation date and target_end_date is <= 60 days,
  use the last observed admissions value (persistence).
- If gap > 60 days (long-lag), compute analogue_center = target_end_date - 364 days.
  Select all history rows with dates in [analogue_center - 42 days, analogue_center + 42 days].
  If count >= 2, set analogue_value = mean of their admissions.
  If count < 2, fall back to the single closest observation to analogue_center (if within 14 days).
  If no observations within 14 days of analogue_center, use median of all history as ultimate fallback.
  Blend: prediction = 0.50 * last_value + 0.50 * analogue_value.
- Clamp to >= 0.

Rationale: A single-point annual analogue is subject to week-to-week noise in flu
admissions. Averaging all observations within a 12-week window centered on the
analogue date captures the robust seasonal level while smoothing stochastic
variation, reducing variance in the long-lag forecast.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: if history has fewer than 2 rows, use the single value
    if len(df) < 2:
        prediction = max(0.0, float(df.iloc[0]["admissions"]))
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Get last observation
    last_date = df.iloc[-1]["date"]
    last_value = float(df.iloc[-1]["admissions"])

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    if gap <= 60:
        # Short lag: use the most recent observed value
        prediction = last_value
    else:
        # Long lag: window average analogue
        analogue_center = target_end_date - pd.Timedelta(days=364)
        window_start = analogue_center - pd.Timedelta(days=42)
        window_end = analogue_center + pd.Timedelta(days=42)

        # Select rows within the 12-week window
        mask = (df["date"] >= window_start) & (df["date"] <= window_end)
        window_rows = df[mask]

        if len(window_rows) >= 2:
            # Use mean of all observations in the window
            analogue_value = float(window_rows["admissions"].mean())
        elif len(window_rows) == 1:
            # Single observation in window: check if within 14 days of centre
            single_date = window_rows.iloc[0]["date"]
            diff_days = abs((single_date - analogue_center).days)
            if diff_days <= 14:
                analogue_value = float(window_rows.iloc[0]["admissions"])
            else:
                # Ultimate fallback: median of all history
                analogue_value = float(np.median(df["admissions"].values))
        else:
            # No observations in window: find closest to analogue_center
            date_diffs = (df["date"] - analogue_center).abs()
            idx = date_diffs.idxmin()
            min_diff_days = date_diffs[idx].days
            if min_diff_days <= 14:
                analogue_value = float(df.iloc[idx]["admissions"])
            else:
                # Ultimate fallback: median of all history
                analogue_value = float(np.median(df["admissions"].values))

        prediction = 0.50 * last_value + 0.50 * analogue_value

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))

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
