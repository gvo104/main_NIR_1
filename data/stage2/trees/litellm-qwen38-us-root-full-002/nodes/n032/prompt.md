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

sample_id: n032. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n015-d000", "hypothesis": "For lag<=28 origins, OLS trend uses only the recent 2024 trajectory and discards prior-year seasonal growth. Scaling the last observed week by the previous-year week-over-week change from the last week's 52-week analogue to the target's 52-week analogue should improve short-lag MAE when both previous-year dates are available, and it produces origin-specific predictions rather than repeated trend values.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. Compute last_date, last_adm, and lag=(target_end_date-last_date).days. If lag<=28: compute target_analogue=target_end_date-364d and last_analogue=last_date-364d. For each analogue, if multiple rows share the exact date use their median; if no exact row, use the nearest row within 14 calendar days, with ties broken by earliest date. If either value is missing, nonfinite, or last_val<=0, fall back to the parent short-lag OLS trend on the last up-to-6 rows, or persistence if fewer than 3 rows. Otherwise prediction=last_adm*target_val/last_val. Clip to 0 and replace any nonfinite result with the OLS/persistence fallback. If lag>28, keep the parent long-lag seasonal window median unchanged. Use only history.csv rows; all operations are deterministic and linear in history length.", "rationale": "short_lag provides last observation 2024-11-09=2516, previous-year same-week 2023-11-11=2776, and target analogue 2023-11-25=4387, so a usable YoY seasonal growth factor exists.", "title": "Short-lag YoY seasonal scaling", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Uses the short-lag YoY branch because 2024-11-09 to 2024-11-23 is 14 days; exact analogues exist, so prediction is 2516*4387/2776, approximately 3976.1, finite nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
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
