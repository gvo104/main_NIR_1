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

sample_id: n083. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n040-d001", "hypothesis": "Using a single prior-year point for the seasonal ratio and long-gap fallback introduces unnecessary noise. Averaging prior-year values within ±7 days of the reference date reduces variance in the seasonal anchor, improving stability for both short-lag and long-gap origins.", "implementation_instructions": "Replace the find_value() function with a window_mean() function that returns the mean of all admissions values whose dates fall within ±7 days of the target date. For the seasonal ratio: y_target_prior = window_mean(target_end_date - 364d), y_dlast_prior = window_mean(d_last - 364d). For the long-gap fallback: prediction = window_mean(target_end_date - 364d). Fallback: if no values exist in the ±7-day window, fall back to the single closest value within 3 days (original tolerance); if still none, use y_last. Keep the 0.5/0.5 blend weight unchanged. Required inputs: same as parent.", "rationale": "The seasonal ratio alone (n008) had the worst MAE (308.50) in the ancestor path, suggesting the single-point seasonal reference is noisy. The long-gap fallback also relies on one prior-year observation, which could be stabilized by window averaging over the 7 origins with gaps of 161–203 days.", "title": "Window-averaged seasonal reference", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "Long-gap branch active (gap=203>28). Prediction = mean of prior-year values within ±7 days of 2023-11-18; should be a positive finite number in the range [40,100], centered near 72."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 236.19878113885898. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal-momentum blend for short-lag weekly Illinois influenza hospital admissions.

Mechanism:
  1. Read task.json and history.csv; filter to dates <= issue_date; sort by date.
  2. Compute gap_days = (target_end_date - d_last).days.
  3. If 0 <= gap_days <= 28 (short-lag branch):
     a) Linear trend: select last 3 rows, fit OLS y = a + b*x with x_i = (date_i - d_last).days/7,
        project to x_target = gap_days/7. Call this pred_linear.
     b) Seasonal ratio: find y_target_prior at (target_end_date - 364 days) with 3-day tolerance;
        find y_dlast_prior at (d_last - 364 days) with 3-day tolerance.
        If both found and y_dlast_prior > 0, compute pred_seasonal = y_target_prior * y_last / y_dlast_prior.
     c) If both pred_linear and pred_seasonal are finite and nonnegative, prediction = 0.5 * pred_linear + 0.5 * pred_seasonal.
     d) If seasonal ratio unavailable (missing dates or zero denominator), fall back to pred_linear alone.
     e) If pred_linear is invalid, fall back to pred_seasonal alone.
  4. If gap_days > 28 or short-lag branch fails entirely (long-gap fallback):
     find value at (target_end_date - 364 days) with 3-day tolerance; if found use it, else use y_last, else 0.
  5. Clamp to nonnegative finite. Write to ./working/prediction.json.

Applicability: Best when the last observation is within ~4 weeks of the target
(short-lag origins). Combines current momentum (linear trend) with prior-year
seasonal shape (ratio method) to reduce variance from either signal's weakness.
For stale origins (long gaps), falls back to the prior-year same-week value.

Deviation from parent: The parent uses pure linear momentum for short-lag origins.
This version blends the linear trend with a 52-week seasonal ratio at equal weights,
capturing both current intensity/direction and the prior-year seasonal anchor.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    task_path = "./input/task.json"
    with open(task_path, "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    history_path = "./input/history.csv"
    df = pd.read_csv(history_path, parse_dates=["date"])

    # Handle edge case: empty history
    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Sort by date and filter to observations published by issue_date
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Build date-to-admissions map and list of dates
    date_map = dict(zip(df["date"], df["admissions"]))
    dates = df["date"].tolist()

    # Get last observation
    d_last = df["date"].iloc[-1]
    y_last = float(df["admissions"].iloc[-1])

    # Function to find value at a target date with tolerance
    def find_value(target_date, tol_days=3):
        """Find admissions value at target_date, allowing up to tol_days drift."""
        if target_date in date_map:
            return float(date_map[target_date])
        best_date = None
        best_diff = tol_days + 1
        for d in dates:
            diff = abs((d - target_date).days)
            if diff < best_diff:
                best_diff = diff
                best_date = d
        if best_date is not None and best_diff <= tol_days:
            return float(date_map[best_date])
        return None

    # Compute gap
    gap_days = (target_end_date - d_last).days
    x_target = gap_days / 7.0

    prediction = None

    # Short-lag branch: gap_days <= 28 and gap_days >= 0
    if 0 <= gap_days <= 28:
        pred_linear = None
        pred_seasonal = None

        # a) Linear trend from last 3 rows
        recent = df.tail(3).reset_index(drop=True)
        n = len(recent)

        if n >= 2:
            x = ((recent["date"] - d_last).dt.days / 7.0).values.astype(float)
            y = recent["admissions"].values.astype(float)

            if x.max() - x.min() > 0:
                xbar = x.mean()
                ybar = y.mean()
                Sxx = np.sum((x - xbar) ** 2)

                if Sxx > 0:
                    b = np.sum((x - xbar) * (y - ybar)) / Sxx
                    a = ybar - b * xbar
                    pred = a + b * x_target

                    if np.isfinite(pred) and pred >= 0:
                        pred_linear = pred

        # b) Seasonal ratio using prior-year values
        y_target_prior = find_value(
            target_end_date - pd.Timedelta(days=364), tol_days=3
        )
        y_dlast_prior = find_value(d_last - pd.Timedelta(days=364), tol_days=3)

        if (
            y_target_prior is not None
            and y_dlast_prior is not None
            and y_dlast_prior > 0
        ):
            pred_seasonal = y_target_prior * y_last / y_dlast_prior
            if not np.isfinite(pred_seasonal) or pred_seasonal < 0:
                pred_seasonal = None

        # c, d, e) Blend or fallback
        if pred_linear is not None and pred_seasonal is not None:
            prediction = 0.5 * pred_linear + 0.5 * pred_seasonal
        elif pred_linear is not None:
            prediction = pred_linear
        elif pred_seasonal is not None:
            prediction = pred_seasonal

    # Fallback / long-gap branch
    if prediction is None:
        y_target_prior = find_value(
            target_end_date - pd.Timedelta(days=364), tol_days=3
        )
        if y_target_prior is not None:
            prediction = y_target_prior
        else:
            prediction = y_last

    # Ensure prediction is finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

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
