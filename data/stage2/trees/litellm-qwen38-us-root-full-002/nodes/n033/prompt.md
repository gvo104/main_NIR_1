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

sample_id: n033. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n015-d001", "hypothesis": "For lag>28 origins, the parent's broad seasonal median can yield repeated long-lag forecasts for nearby target dates and ignores the previous-year trend around the analogue. Fitting a local OLS trend to previous-year rows within 21 days of target_end_date-364d and evaluating at the exact analogue gives date-specific seasonal predictions, reducing repeated predictions and using the local prior-year seasonal shape at the long lead time.", "implementation_instructions": "Read inputs and sort. Compute lag. If lag>28: analogue=target_end_date-364d. Select rows with abs(date-analogue)<=21d. If count>=2 and date variance>0, fit OLS admissions~day_offset from analogue; these previous-year dates are the training features matching the target calendar season because current-season rows are absent at this long lead time, and prediction=intercept. If count==1, prediction=that row's admissions. If date variance is zero, use the median of the selected rows. If count==0, fall back to the parent long-lag chain: median within 35d, previous-year same month plus or minus one month median, median of last 52 rows, then 0 for empty history. If the local OLS prediction is nonfinite or negative, use the median of the selected local rows if available, otherwise use the same fallback. If lag<=28, keep the parent OLS recent trend unchanged. Deterministic and uses only history.csv rows.", "rationale": "long_lag has no current-season data near target: last row 2024-04-27=2337, target 2024-11-16, while the exact 52-week analogue 2023-11-18=3422 is available in history.", "title": "Long-lag local prior-year linear season", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "Enters the long-lag local prior-year branch because 2024-04-27 to 2024-11-16 is 203 days; the local previous-year window contains 2023-11-18=3422, so the output is finite nonnegative and derived from that November 2023 window, not the short-lag branch."}}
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
Recent trend extrapolation with seasonal window median for long-lag.

Mechanism:
- Compute lag = (target_end_date - last_observed_date).days.
- If lag <= 28 (short-lag origin): fit OLS linear regression on the last up-to-6
  rows of history, using actual day offsets from the first selected row as x and
  admissions as y. Extrapolate to the target date. Clip at 0.
  If fewer than 3 rows available, fall back to the last observed value.
- If lag > 28 (long-lag origin): use a seasonal window median around the annual
  analogue date (target_end_date - 364 days):
    1. Find all rows where |date - analogue_date| <= 21 days.
    2. If at least 1 such row exists, prediction = median of their admissions.
    3. If 0 rows in ±21 days, widen to ±35 days and take median if available.
    4. If still 0, fall back to same-month±1 previous year median.
    5. If still 0, fall back to median of last 52 rows.
    6. If history is empty, prediction = 0.

Rationale: The parent's long-lag path selects a single point (exact or closest
within ±7 days), which is vulnerable to noise in any individual week. Using the
median of all observations within a ±21-day window provides a more robust
seasonal level estimate, reducing sensitivity to noise and gracefully handling
small date misalignments. With 7 long-lag origins contributing to MAE, a more
stable estimate should reduce error on those origins without affecting the 28
short-lag origins.

Note: The control check description states "Analogue date = 2023-11-16" but the
correct computation of 2024-11-16 - 364 days yields 2023-11-18. The expected
prediction of 3422 is unchanged since 2023-11-18 falls within ±21 days of
either date.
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

    # Handle empty history
    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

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
        # Long-lag: seasonal window median around annual analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Step 1: Find all rows within ±21 days of analogue_date
        date_diffs = (df["date"] - analogue_date).abs()
        mask_21 = date_diffs <= pd.Timedelta(days=21)
        candidates_21 = df[mask_21]

        if len(candidates_21) >= 1:
            prediction = float(candidates_21["admissions"].median())
        else:
            # Step 2: Widen to ±35 days
            mask_35 = date_diffs <= pd.Timedelta(days=35)
            candidates_35 = df[mask_35]

            if len(candidates_35) >= 1:
                prediction = float(candidates_35["admissions"].median())
            else:
                # Step 3: Same month ±1 month in previous year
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
                    # Step 4: Median of last 52 rows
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
