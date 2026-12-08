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
{"direction_id": "n006-d001", "hypothesis": "A single observation at the exact 52-week-prior date is a noisy estimate of the seasonal level. Averaging all observations within ±14 days of the seasonal date reduces variance by pooling 3-4 weekly readings around the target week, yielding a more stable seasonal anchor. This refinement is most impactful for long-lag origins where the seasonal value is the sole forecast signal and a single noisy week could over- or under-shoot the true seasonal level.", "implementation_instructions": "1. Read ./input/task.json for target_end_date. Read ./input/history.csv, parse dates, sort ascending. 2. Compute last_obs_date = max(history['date']). Compute lag_days = (target_end_date - last_obs_date).days. 3. If lag_days <= 28: prediction = float(last row admissions) (persistence, same as parent hybrid). 4. If lag_days > 28: compute seasonal_date = target_end_date - 364 days. Select all rows where |row_date - seasonal_date| <= 14 days. If at least one such row exists: prediction = mean of their admissions values. 5. Fallback if no rows within ±14 days: widen to ±28 days and take the mean of those. If still none, fall back to mean of observations in the same month ±1 month as target_end_date (any year). If that set is empty, use overall mean. If history is empty, prediction = 0. 6. Clamp to nonnegative finite. Write to ./working/prediction.json.", "rationale": "In the long_lag fixed input, the calendar row 2023-11-18 has value 3422, but adjacent weeks in the same season likely differ by hundreds of admissions due to week-to-week noise in flu admissions. The parent's point estimate inherits this full noise, whereas a 3-4 week average smooths it while preserving the seasonal level signal.", "title": "Smoothed multi-week seasonal reference for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2024-04-20"], "expected": "lag_days = (2024-11-16 - 2024-04-27).days = 203 > 28, so the smoothed seasonal branch is taken. seasonal_date = 2023-11-18. The prediction equals the mean of all history observations within ±14 days of 2023-11-18 (including the value 3422 on 2023-11-18), which must be a finite positive number distinct from the single-point value 3422 unless it is the only observation in the window."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 9213.828571428572. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal Naive (52-week calendar lag) for weekly US influenza hospital admissions.

Mechanism: The forecast for target_end_date is the observed admissions value
at the same calendar date 52 weeks (364 days) prior. This captures the dominant
seasonal level of flu admissions, which is the primary driver of weekly variation.

For long-lag origins (161-203 days), where the last observation is from a
completely different season (e.g., spring values used to predict fall targets),
the 52-week-prior value anchors to the correct seasonal level. For short-lag
origins, it provides a stable seasonal reference competitive with persistence.

Fallback hierarchy:
1. Exact match at target_end_date - 364 days
2. Nearest observation within ±14 days of seasonal date
3. Nearest observation within ±28 days of seasonal date
4. Mean of observations in same month ± 1 month as target_end_date (any year)
5. Overall mean of all admissions

Applicability: Best when the seasonal pattern is stable year-over-year, which is
the case for US influenza hospital admissions driven by annual flu season.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute seasonal date: exactly 52 weeks (364 days) before target
    seasonal_date = target_end_date - pd.Timedelta(days=364)

    # Step 1: Exact match at seasonal_date
    exact_mask = df["date"] == seasonal_date
    if exact_mask.any():
        prediction = float(df.loc[exact_mask, "admissions"].iloc[0])
    else:
        # Compute absolute date differences from seasonal_date
        date_diff = (df["date"] - seasonal_date).abs()

        # Step 2: Nearest within ±14 days
        within_14 = date_diff <= pd.Timedelta(days=14)
        if within_14.any():
            candidates = df[within_14]
            min_diff = (candidates["date"] - seasonal_date).abs().min()
            closest = candidates[(candidates["date"] - seasonal_date).abs() == min_diff]
            prediction = float(closest["admissions"].iloc[0])
        else:
            # Step 3: Nearest within ±28 days
            within_28 = date_diff <= pd.Timedelta(days=28)
            if within_28.any():
                candidates = df[within_28]
                min_diff = (candidates["date"] - seasonal_date).abs().min()
                closest = candidates[
                    (candidates["date"] - seasonal_date).abs() == min_diff
                ]
                prediction = float(closest["admissions"].iloc[0])
            else:
                # Step 4: Mean of observations in same month ± 1 month (any year)
                target_month = target_end_date.month
                valid_months = set()
                for dm in [-1, 0, 1]:
                    m = (target_month - 1 + dm) % 12 + 1
                    valid_months.add(m)

                month_mask = df["date"].dt.month.isin(valid_months)
                if month_mask.any():
                    prediction = float(df.loc[month_mask, "admissions"].mean())
                else:
                    # Step 5: Overall mean
                    prediction = float(df["admissions"].mean())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].mean())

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
