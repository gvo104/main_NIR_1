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

sample_id: n011. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n004-d001", "hypothesis": "For multi-month target lags, the 52-week target week is the correct seasonal phase, but the raw prior-year value discards the observed current-season intensity. Scaling the prior-year target by the latest observation divided by the prior-year same date should improve long-lag MAE when the current season is clearly higher or lower than the prior season at the comparable point.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; keep finite rows with date <= issue_date. If empty, prediction=0. latest_date=max(date), latest_val. seasonal_val = parent 52-week anchor: exact target_end_date-52w, else nearest within 7 days, else median in [target-56w,target-48w], else latest_val. target_lag_days=(target_end_date-latest_date).days. If target_lag_days > 105: prior_date=latest_date-52w; prior_val=exact or nearest within 7 days. If prior_val is finite and >0, ratio=latest_val/prior_val; otherwise ratio=1. factor=1 + 0.5*min(1,max(-1,ratio-1)); prediction=seasonal_val*factor. If target_lag_days <= 105: prediction=latest_val. If prediction is non-finite, use latest_val if available else 0. Clip to >=0 and write finite nonnegative prediction.json.", "rationale": "long_lag supplies current spring 2024-04-27=2337, prior-year same date 2023-04-29=909, and prior-year target week 2023-11-18=3422, so the current season is much higher than the prior season at the comparable date.", "title": "Long-lag prior-year trajectory scaled by current same-date level", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"], "expected": "target_lag_days=203 selects the long branch; seasonal_val is 3422 from 2023-11-18, and 2337 divided by prior same-date 909 gives ratio >1, so the damped factor is >1 and the forecast is strictly greater than 3422."}}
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
Prior-year same-week seasonal anchor for weekly US influenza hospital admissions.

Mechanism: Influenza admissions are strongly seasonal. The 52-week-prior target
week is a date-specific signal that captures the seasonal pattern. The forecast
is the admissions value from the week exactly 52 weeks before target_end_date.

Steps:
1. Read task.json for target_end_date and issue_date.
2. Read history.csv, parse dates, keep rows with date <= issue_date and finite admissions.
3. Compute anchor_date = target_end_date - 52 weeks.
4. If exact date exists in history, use its admissions.
5. Otherwise, find the closest date within 7 days of anchor_date.
6. If none within 7 days, use median of admissions in [target-56w, target-48w].
7. If none in that range, use the most recent observation.
8. If history is empty, return 0.
9. Clip to >= 0.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deviation: None; implements the planner direction exactly.
"""

import json
import os
from datetime import timedelta

import pandas as pd
import numpy as np


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    # Read history
    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])

    # Keep finite rows with date <= issue_date
    df = df[df["date"] <= issue_date].copy()
    df = df[np.isfinite(df["admissions"])].copy()

    if df.empty:
        prediction = 0.0
    else:
        # Compute anchor date: exactly 52 weeks before target
        anchor_date = target_end_date - timedelta(weeks=52)

        # Try exact date match
        exact = df[df["date"] == anchor_date]
        if not exact.empty:
            prediction = float(exact.iloc[0]["admissions"])
        else:
            # Find closest date within 7 days of anchor
            day_diff = (df["date"] - anchor_date).dt.days.abs()
            candidates = df[day_diff <= 7]
            if not candidates.empty:
                # Get index of minimum absolute day difference
                best_idx = day_diff[candidates.index].idxmin()
                prediction = float(df.loc[best_idx, "admissions"])
            else:
                # Median of rows between target - 56 weeks and target - 48 weeks
                lower = target_end_date - timedelta(weeks=56)
                upper = target_end_date - timedelta(weeks=48)
                window = df[(df["date"] >= lower) & (df["date"] <= upper)]
                if not window.empty:
                    prediction = float(window["admissions"].median())
                else:
                    # Fallback: most recent observation
                    prediction = float(df.loc[df["date"].idxmax(), "admissions"])

    prediction = max(0.0, prediction)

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
