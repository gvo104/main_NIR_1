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

sample_id: n046. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n022-d000", "hypothesis": "For lag_days <=28, the last observation is two weeks before target. The prior-year change from the week 364 days before the last observation to the week 364 days before target is a lead-time matched seasonal velocity signal. Scaling persistence by that clipped ratio when it is above 1 should reduce underprediction in rising flu weeks, while keeping persistence when the ratio is <=1 preserves the parent's robustness in flat or falling weeks.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, sort ascending, and use only rows already in history. If history is empty or target_end_date is unavailable, write 0. Compute lag_days=(target_end_date-last_date).days. For lag_days<=28: base=last admissions. Set target_prior_anchor=target_end_date-364d and base_prior_anchor=last_date-364d. For each anchor choose the history date with minimum absolute difference within 14 days; if none, choose the overall nearest if within 21 days, otherwise None; on ties choose the earlier date. If target_prior is None or base_prior is None or base_prior<=0: if base==0 and target_prior is not None and target_prior>0, forecast=target_prior; otherwise forecast=base. Otherwise ratio=target_prior/base_prior. If base==0, forecast=target_prior if target_prior>0 else 0. If ratio<=1.0, forecast=base. If ratio>1.0, forecast=base*min(ratio,2.0). For lag_days>28 retain the parent annual-analogue branch unchanged. Replace non-finite values with 0, clamp to max(0, forecast), and write finite JSON.", "rationale": "The fixed short_lag case has last observed 2024-11-09=34, while the 364-day target analogue 2023-11-25=102 and 364-day last-row analogue 2023-11-11=54 give a 2-week prior-year rise of about 1.89 that pure persistence discards.", "title": "Bounded seasonal-ratio persistence for short lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "Short-lag branch; base 34, target_prior 102, base_prior 54, ratio 1.888 is >1 and <=2, so prediction=34*102/54, about 64.22."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 265.0857142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Persistence / seasonal switch for weekly Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short-lag branch): Use pure persistence — the last observed
  admissions value as the forecast. Rationale: week-to-week variance in flu
  admissions makes 6-week linear trend fitting unreliable at 1-2 week horizons.
  Persistence is a robust baseline that avoids over-extrapolation of noisy trends.
- If lag_days > 28 (long-lag branch): Use the annual analogue (target_end_date - 364 days)
  with a fallback chain: closest observation within ±7 days, then ±14 days,
  then prior-year same-month median, then overall median.

Clamp to max(0, forecast). Fallback: if history is empty, forecast = 0.0.

Deviation from parent (n010): Replaced linear trend extrapolation in the short-lag
branch with simple persistence, based on evidence that persistence (n004, MAE 265.09)
outperforms linear trend (n010, MAE 278.89) at 1-2 week horizons.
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

    # Fallback: empty history
    if len(df) == 0:
        forecast = 0.0
    else:
        last_observed_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_observed_date).days

        if lag_days <= 28:
            # Short-lag branch: pure persistence (last observed value)
            forecast = float(df["admissions"].iloc[-1])
        else:
            # Long-lag branch: annual analogue logic
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()

            forecast = None

            # Try ±7 days first
            mask_7 = date_diffs <= pd.Timedelta(days=7)
            if mask_7.any():
                candidates = df[mask_7]
                closest_idx = (candidates["date"] - anchor).abs().idxmin()
                forecast = float(df.loc[closest_idx, "admissions"])
            else:
                # Try ±14 days
                mask_14 = date_diffs <= pd.Timedelta(days=14)
                if mask_14.any():
                    candidates = df[mask_14]
                    closest_idx = (candidates["date"] - anchor).abs().idxmin()
                    forecast = float(df.loc[closest_idx, "admissions"])
                else:
                    # Fallback: median of observations in the same month of the prior year
                    target_month = target_end_date.month
                    prior_year = target_end_date.year - 1

                    month_mask = (df["date"].dt.month == target_month) & (
                        df["date"].dt.year == prior_year
                    )
                    if month_mask.any():
                        forecast = float(df.loc[month_mask, "admissions"].median())
                    else:
                        # Last resort: overall median
                        forecast = float(df["admissions"].median())

    # Clamp to nonnegative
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
