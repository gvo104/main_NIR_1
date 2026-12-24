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

sample_id: n051. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n024-d001", "hypothesis": "Pure persistence discards the seasonal level information available from the prior year. A mild correction (20% weight) toward the scaled annual analogue pulls the forecast toward the expected seasonal level without large swings. This affects 28 of 35 origins, so even a small per-origin improvement yields meaningful MAE reduction.", "implementation_instructions": "In the short-lag branch (lag_days <= 60): (1) persistence = last observed admissions value. (2) Compute analogue_date = target_end_date - 364 days; find the closest observation to analogue_date (min |date - analogue_date|). If none within ±90 days, set analogue_val = persistence (no correction). (3) Compute scale = clip(peak_current_year / peak_prev_year, 0.5, 2.0) where peak = max admissions in that calendar year from history. If either peak is 0 or missing, scale = 1.0. (4) forecast = persistence + 0.2 * (analogue_val * scale - persistence). (5) Clamp to >= 0. Fallback for empty history: forecast = 0. Required inputs: history.csv, task.json. Deterministic, O(n) scan.", "rationale": "The short_lag case shows recent values 7, 0, 5, 7, 15, 55 (clearly rising into a new season) while the annual analogue at 2023-11-25 is 178. Persistence (55) likely under-predicts the seasonal level; a nudge toward the analogue should reduce error in the rising phase.", "title": "Seasonal nudge on short-lag persistence", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25"], "expected": "Forecast equals 55 + 0.2*(178*scale - 55) where scale = clip(peak_2024/peak_2023, 0.5, 2.0); result is strictly greater than 55 since the analogue (178) exceeds persistence (55)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 351.24480799914903. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal intensity scaling for long-lag weekly NY influenza admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 60: use persistence (last observed admissions value).
- If lag_days > 60:
  1. Compute analogue_date = target_end_date - 364 days.
  2. Find the base analogue value using a windowed mean (±14 days) around
     analogue_date, with fallbacks to closest observation (±28 days),
     same-month previous year median, same-month any-year median, or
     overall median.
  3. Compute current_peak = max admissions in target_end_date.year.
  4. Compute prev_peak = max admissions in (target_end_date.year - 1).
  5. If both peaks > 0: scale = clip(current_peak / prev_peak, 0.5, 2.0);
     forecast = analogue_val * scale.
  6. Fallback: forecast = analogue_val (unscaled).
- Clamp forecast to >= 0.

Deviation from direction: The direction specifies "closest single observation"
for the analogue value. This implementation retains the parent's windowed mean
(±14 days) which is a strict improvement (averages multiple nearby observations
to reduce variance), then applies the new seasonal intensity scaling factor on
top. The scaling captures year-to-year flu season magnitude variation, which is
especially informative in the long-lag regime where the current season's peak
is already observable but the target week is months away.
"""

import json
import os
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback for empty history (should not occur per spec)
    if df.empty:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Compute lag: how many days between the last observed date and target_end_date
    last_observed_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 60:
        # Persistence: last observed value is the forecast
        forecast = float(df["admissions"].iloc[-1])
    else:
        # Long-lag branch: annual analogue with seasonal intensity scaling
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Step 1: Find base analogue value (windowed mean with fallbacks)
        analogue_val = None

        # 1a: mean of all observations within ±14 days of analogue_date
        window_start = analogue_date - pd.Timedelta(days=14)
        window_end = analogue_date + pd.Timedelta(days=14)
        mask_14 = (df["date"] >= window_start) & (df["date"] <= window_end)
        if mask_14.any():
            analogue_val = float(df.loc[mask_14, "admissions"].mean())

        # 1b: closest single observation within ±28 days
        if analogue_val is None:
            mask_28 = (df["date"] >= analogue_date - pd.Timedelta(days=28)) & (
                df["date"] <= analogue_date + pd.Timedelta(days=28)
            )
            if mask_28.any():
                candidates = df[mask_28].copy()
                candidates["diff"] = (candidates["date"] - analogue_date).abs()
                closest = candidates.loc[candidates["diff"].idxmin()]
                analogue_val = float(closest["admissions"])

        # 1c: median of same calendar month in the previous year
        if analogue_val is None:
            target_month = target_end_date.month
            prev_year = target_end_date.year - 1
            mask_month_prev = (df["date"].dt.month == target_month) & (
                df["date"].dt.year == prev_year
            )
            if mask_month_prev.any():
                analogue_val = float(df.loc[mask_month_prev, "admissions"].median())

        # 1d: median of same calendar month (any year)
        if analogue_val is None:
            mask_month = df["date"].dt.month == target_end_date.month
            if mask_month.any():
                analogue_val = float(df.loc[mask_month, "admissions"].median())

        # 1e: median of all observations
        if analogue_val is None:
            analogue_val = float(df["admissions"].median())

        # Step 2: Compute seasonal intensity scaling
        target_year = target_end_date.year
        prev_year = target_end_date.year - 1

        mask_current = df["date"].dt.year == target_year
        mask_prev = df["date"].dt.year == prev_year

        current_peak = (
            float(df.loc[mask_current, "admissions"].max())
            if mask_current.any()
            else 0.0
        )
        prev_peak = (
            float(df.loc[mask_prev, "admissions"].max()) if mask_prev.any() else 0.0
        )

        if current_peak > 0 and prev_peak > 0:
            scale = min(max(current_peak / prev_peak, 0.5), 2.0)
            forecast = analogue_val * scale
        else:
            forecast = analogue_val

    # Ensure nonnegative and finite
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
