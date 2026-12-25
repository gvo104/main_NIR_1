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

sample_id: n015. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n006-d001", "hypothesis": "For long-lag origins, using the median of all observations within ±21 days of the annual analogue date provides a more robust seasonal level estimate than the single closest point, reducing sensitivity to noise in any individual week and gracefully handling small date misalignments.", "implementation_instructions": "For lag > 28 (long-lag): (1) Compute analogue_date = target_end_date - 364 days. (2) Find all rows where |date - analogue_date| <= 21 days. (3) If at least 1 such row exists, prediction = median of their admissions values. (4) If 0 rows in ±21 days, widen to ±35 days and take median if available. (5) If still 0, fall back to parent's chain: same-month±1 previous year median, then last-52 median. (6) If history is empty, prediction = 0. For lag <= 28: retain parent's OLS trend extrapolation unchanged. Ensure output is finite and nonnegative.", "rationale": "The parent's long-lag path selects a single point (exact or closest within ±7 days), which is vulnerable to noise. With 7 long-lag origins contributing to MAE, a more stable estimate of the seasonal level at the target date should reduce error on those origins without affecting the 28 short-lag origins.", "title": "Seasonal window median for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2024-04-20"], "expected": "Method enters long-lag branch (lag=203 > 28). Analogue date = 2023-11-16. The calendar row 2023-11-18 (3422) falls within ±21 days. With one point in the window, prediction = 3422 (median of a single value)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6423.668027210882. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Recent trend extrapolation with seasonal fallback.

Mechanism:
- Compute lag = (target_end_date - last_observed_date).days.
- If lag <= 28 (short-lag origin): fit OLS linear regression on the last up-to-6
  rows of history, using actual day offsets from the first selected row as x and
  admissions as y. Extrapolate to the target date. Clip at 0.
  If fewer than 3 rows available, fall back to the last observed value.
- If lag > 28 (long-lag origin): use the annual analogue (target_end_date - 364
  days) with a fallback chain: exact match, ±7 days, same-month±1 previous year
  median, last-52 median.

Rationale: The parent (annual analogue, MAE 9213.83) underperforms the simple
persistence baseline (MAE 6332.71) because on 28 of 35 origins the last
observation is only ~14 days before the target, and a linear trend on recent
data captures the current trajectory far better than a 52-week-prior analogue.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_observed_date = df.iloc[-1]["date"]
    lag = (target_end_date - last_observed_date).days

    if lag <= 28:
        # Short-lag: trend extrapolation on recent observations
        n = min(6, len(df))
        if n < 3:
            prediction = float(df.iloc[-1]["admissions"])
        else:
            recent = df.tail(n).reset_index(drop=True)
            first_date = recent.iloc[0]["date"]
            x = (recent["date"] - first_date).dt.days.values.astype(float)
            y = recent["admissions"].values.astype(float)

            # OLS linear fit: y = slope * x + intercept
            slope, intercept = np.polyfit(x, y, 1)

            # Target x: days from first selected date to target_end_date
            target_x = float((target_end_date - first_date).days)

            prediction = intercept + slope * target_x
            prediction = max(0.0, prediction)
    else:
        # Long-lag: annual analogue with fallback chain
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Fallback 1: Exact match
        exact = df[df["date"] == analogue_date]
        if len(exact) > 0:
            prediction = float(exact.iloc[0]["admissions"])
        else:
            # Fallback 2: Closest date within ±7 days
            date_diffs = (df["date"] - analogue_date).abs()
            mask = date_diffs <= pd.Timedelta(days=7)
            candidates = df[mask]
            if len(candidates) > 0:
                closest_idx = date_diffs[mask].idxmin()
                prediction = float(df.loc[closest_idx, "admissions"])
            else:
                # Fallback 3: Median of same month ±1 month in previous year
                target_month = target_end_date.month
                prev_year = target_end_date.year - 1
                months_in_range = set()
                for offset in [-1, 0, 1]:
                    m = (target_month + offset - 1) % 12 + 1
                    months_in_range.add(m)

                mask3 = (df["date"].dt.month.isin(months_in_range)) & (
                    df["date"].dt.year == prev_year
                )
                candidates3 = df[mask3]
                if len(candidates3) > 0:
                    prediction = float(candidates3["admissions"].median())
                else:
                    # Fallback 4: Median of last 52 rows
                    last52 = df.tail(52)
                    prediction = float(last52["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = float(df.iloc[-1]["admissions"])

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
