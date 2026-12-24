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

sample_id: n066. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n032-d000", "hypothesis": "For lag<=28 origins, the prior-year ratio captures seasonal acceleration but can be displaced from the current trajectory; averaging it with the six-week OLS trend bounds the forecast to recently observed levels, expected to reduce MAE on the 28 short-lag validation origins when the seasonal ratio and recent trend disagree.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. If empty, write 0. Compute last_date, last_adm, lag=(target_end_date-last_date).days. If lag<=28: compute S with parent short-lag logic: target_analogue=target_end_date-364 days, last_analogue=last_date-364 days, lookup exact or nearest within 14 days; if either value is missing/nonfinite or last_val<=0, set S=OLS. Otherwise S=last_adm*target_val/last_val, clipped to >=0 and replaced by OLS if nonfinite. Compute T as OLS on the last up-to-6 rows with x=days from the first of those rows and target_x=days to target_end_date; if fewer than 3 rows use persistence; clip >=0 and replace nonfinite with persistence. Final=(S+T)/2 if both finite, otherwise the finite one, otherwise last_adm. If lag>28, keep parent long-lag seasonal window median unchanged. Ensure prediction is finite nonnegative and write ./working/prediction.json.", "rationale": "short_lag recent_rows rise from 287 on 2024-10-05 to 2516 on 2024-11-09, while calendar_rows 2023-11-11=2776 and 2023-11-25=4387 make the parent YoY scale high; the parent discards its OLS estimate except as fallback.", "title": "Short-lag average of YoY scale and six-week OLS trend", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "short-lag branch executes; analogue windows for 2023-11-23 and 2023-11-09 contain 2023-11-25 (4387) and 2023-11-11 (2776); T uses last six rows ending 2024-11-09 (2516); output finite nonnegative and, when both S and T finite, between S and T."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 4946.142151755334. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Short-lag YoY seasonal scaling with parent long-lag seasonal window median.

Mechanism:
- Compute lag = (target_end_date - last_observed_date).days.
- If lag <= 28 (short-lag origin):
    1. Compute target_analogue = target_end_date - 364 days.
    2. Compute last_analogue = last_date - 364 days.
    3. For each analogue date, look up the admissions value:
       a. If one or more rows have the exact date, use their median.
       b. Otherwise, find the nearest row within 14 calendar days
          (ties broken by earliest date).
    4. If either analogue value is missing, nonfinite, or last_val <= 0,
       fall back to OLS trend on the last up-to-6 rows (persistence if < 3 rows).
    5. Otherwise: prediction = last_adm * target_val / last_val.
    6. Clip to 0; replace nonfinite with the OLS/persistence fallback.
- If lag > 28 (long-lag origin): use the parent's seasonal window median
  around the annual analogue date (±21 days, widen to ±35, same-month±1 prev
  year, last-52 median, or 0).

Rationale: For short-lag origins, the OLS trend extrapolates only the recent
trajectory and ignores the seasonal growth pattern from the previous year.
Scaling the last observed week by the previous-year week-over-week change
(from last week's 52-week analogue to target's 52-week analogue) captures
the seasonal acceleration/deceleration that is invisible to a short linear
trend, producing origin-specific predictions that better reflect the
expected seasonal level at the target date.
"""

import json
import os
import numpy as np
import pandas as pd


def lookup_analogue_value(df, target_date):
    """Look up admissions for a given date in df.
    - If one or more rows have the exact date, return their median.
    - Otherwise, find the nearest row within 14 calendar days (ties broken by earliest date).
    - Return None if no suitable row found.
    """
    # Exact match
    exact_mask = df["date"] == target_date
    exact_rows = df[exact_mask]
    if len(exact_rows) > 0:
        val = exact_rows["admissions"].median()
        if np.isfinite(val):
            return float(val)

    # Nearest within 14 days
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=14)
    candidates = df[mask]
    if len(candidates) == 0:
        return None

    # Find minimum absolute difference
    min_diff = (candidates["date"] - target_date).abs().min()
    tied = candidates[(candidates["date"] - target_date).abs() == min_diff]
    # Ties broken by earliest date
    best = tied.loc[tied["date"].idxmin()]
    val = float(best["admissions"])
    if np.isfinite(val):
        return val
    return None


def ols_fallback(df, target_end_date):
    """OLS trend on last up-to-6 rows, or persistence if < 3 rows."""
    n = min(6, len(df))
    if n < 3:
        return float(df.iloc[-1]["admissions"])

    recent = df.tail(n).reset_index(drop=True)
    first_date = recent.iloc[0]["date"]
    x = (recent["date"] - first_date).dt.days.values.astype(float)
    y = recent["admissions"].values.astype(float)

    slope, intercept = np.polyfit(x, y, 1)
    target_x = float((target_end_date - first_date).days)

    prediction = intercept + slope * target_x
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = float(df.iloc[-1]["admissions"])
    return prediction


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
    last_adm = float(df.iloc[-1]["admissions"])
    lag = (target_end_date - last_observed_date).days

    if lag <= 28:
        # Short-lag: YoY seasonal scaling
        target_analogue = target_end_date - pd.Timedelta(days=364)
        last_analogue = last_observed_date - pd.Timedelta(days=364)

        target_val = lookup_analogue_value(df, target_analogue)
        last_val = lookup_analogue_value(df, last_analogue)

        if (
            target_val is None
            or last_val is None
            or not np.isfinite(target_val)
            or not np.isfinite(last_val)
            or last_val <= 0
        ):
            # Fallback to OLS/persistence
            prediction = ols_fallback(df, target_end_date)
        else:
            prediction = last_adm * target_val / last_val
            prediction = max(0.0, prediction)
            if not np.isfinite(prediction):
                prediction = ols_fallback(df, target_end_date)
    else:
        # Long-lag: seasonal window median (parent logic unchanged)
        analogue_date = target_end_date - pd.Timedelta(days=364)

        date_diffs = (df["date"] - analogue_date).abs()
        mask_21 = date_diffs <= pd.Timedelta(days=21)
        candidates_21 = df[mask_21]

        if len(candidates_21) >= 1:
            prediction = float(candidates_21["admissions"].median())
        else:
            mask_35 = date_diffs <= pd.Timedelta(days=35)
            candidates_35 = df[mask_35]

            if len(candidates_35) >= 1:
                prediction = float(candidates_35["admissions"].median())
            else:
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
