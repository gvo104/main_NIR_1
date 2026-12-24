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

sample_id: n057. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n027-d001", "hypothesis": "Defining seasons by calendar (Oct 1 to Apr 30) rather than by windows relative to last_date ensures both the current and prior season peaks are captured within complete seasonal cycles. The ratio of these properly aligned peaks provides a meaningful intensity adjustment that the parent's misaligned windows cannot. Bounding the ratio to [0.5, 2.0] prevents extreme values.", "implementation_instructions": "For long-lag origins (gap_days > 21): 1) Compute seasonal_anchor as before. 2) Determine the most recent complete Oct-Apr season ending on or before last_date: season_end_year = year of last_date if last_date month >= 4, else year-1. Current season = [Oct 1 of (season_end_year-1), Apr 30 of season_end_year]. 3) Prior season = [Oct 1 of (season_end_year-2), Apr 30 of (season_end_year-1)]. 4) peak_curr = max admissions in current season window (from df). 5) peak_prior = max admissions in prior season window (from df). 6) If both peaks exist and peak_prior > 0: ratio = clip(peak_curr/peak_prior, 0.5, 2.0); prediction = seasonal_anchor * ratio. 7) Fallback: if either peak is missing or peak_prior == 0, prediction = seasonal_anchor. Keep short-lag branch unchanged. Clamp to max(0, prediction).", "rationale": "In the long_lag case, last_date is 2024-04-27. The parent's 'prior' window [2023-04-29, 2023-10-27] captures the off-season (low values) rather than the 2022-2023 peak (which occurred around Feb-Mar 2023, before 2023-04-29). This makes peak_prior artificially small, inflating the ratio and the prediction.", "title": "Calendar-aligned seasonal peak ratio for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-03-23", "2024-04-27", "2023-11-18"], "expected": "prediction = 3422 * clip(max in [2023-10-01,2024-04-30] / max in [2022-10-01,2023-04-30], 0.5, 2.0); the ratio should be moderate (not >3) since both windows capture full seasons"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 10557.630523513753. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Season-intensity scaling for long-lag origins in weekly US influenza hospital admissions forecasting.

Mechanism:
- For short-lag origins (0 < gap_days <= 21), use the parent's damped linear trend
  from the last up to 4 recent rows (within 35 days of the last observation).
  The trend slope is the median of per-week slopes. Forecast = last_value + 0.5 * slope * (gap_days / 7).
- For long-lag origins (gap_days > 21):
  1. Compute the seasonal anchor (value near target - 52 weeks, with fallbacks).
  2. Compute peak_recent: max admissions in [last_date - 182 days, last_date].
  3. Compute peak_prior: max admissions in [last_date - 364 days, last_date - 182 days].
  4. If both peaks are found and peak_prior > 0: prediction = seasonal_anchor * (peak_recent / peak_prior).
  5. Otherwise: prediction = seasonal_anchor (no scaling).
- Clamp final prediction to max(0, prediction).

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deterministic O(n) per origin.

Deviation from parent: Added season-intensity ratio scaling in the long-lag branch
to account for inter-seasonal variation in influenza severity. When the most recent
completed season was stronger than the prior season, the anchor is scaled upward,
and vice versa.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def compute_seasonal_anchor(df, target):
    """Compute seasonal anchor: value near target - 52 weeks."""
    anchor_date = target - timedelta(weeks=52)

    # Exact match
    exact = df[df["date"] == anchor_date]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])

    # Nearest within 7 days
    diff = (df["date"] - anchor_date).dt.days.abs()
    near_mask = diff <= 7
    if near_mask.any():
        nearest_idx = diff[near_mask].idxmin()
        return float(df.loc[nearest_idx, "admissions"])

    # Median of rows between target - 56 weeks and target - 48 weeks
    lower = target - timedelta(weeks=56)
    upper = target - timedelta(weeks=48)
    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
    if not window.empty:
        return float(window["admissions"].median())

    # Last value
    if not df.empty:
        return float(df.iloc[-1]["admissions"])

    return 0.0


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv(history_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        # Compute seasonal anchor as fallback
        seasonal_anchor = compute_seasonal_anchor(df, target)

        # Last observation
        last = df.iloc[-1]
        last_date = last["date"]
        last_y = float(last["admissions"])
        gap_days = (target - last_date).days

        prediction = None

        # Short-lag damped trend branch
        if 0 < gap_days <= 21:
            cutoff = last_date - timedelta(days=35)
            recent = df[df["date"] >= cutoff]

            if len(recent) >= 3:
                recent_tail = recent.tail(4).reset_index(drop=True)

                slopes = []
                for i in range(1, len(recent_tail)):
                    delta_days = (
                        recent_tail.loc[i, "date"] - recent_tail.loc[i - 1, "date"]
                    ).days
                    if delta_days > 0:
                        y_curr = float(recent_tail.loc[i, "admissions"])
                        y_prev = float(recent_tail.loc[i - 1, "admissions"])
                        slope_i = (y_curr - y_prev) / (delta_days / 7.0)
                        slopes.append(slope_i)

                if slopes:
                    s = float(np.median(slopes))
                    if s > 0 and np.isfinite(s):
                        p = last_y + 0.5 * s * (gap_days / 7.0)
                        if np.isfinite(p) and p >= 0:
                            prediction = p

        # Long-lag branch: season-intensity scaling
        if prediction is None and gap_days > 21:
            # Compute peak_recent: max in [last_date - 182 days, last_date]
            recent_window_start = last_date - timedelta(days=182)
            recent_window = df[
                (df["date"] >= recent_window_start) & (df["date"] <= last_date)
            ]
            peak_recent = (
                float(recent_window["admissions"].max())
                if not recent_window.empty
                else None
            )

            # Compute peak_prior: max in [last_date - 364 days, last_date - 182 days]
            prior_window_start = last_date - timedelta(days=364)
            prior_window_end = last_date - timedelta(days=182)
            prior_window = df[
                (df["date"] >= prior_window_start) & (df["date"] <= prior_window_end)
            ]
            peak_prior = (
                float(prior_window["admissions"].max())
                if not prior_window.empty
                else None
            )

            # Apply scaling if both peaks are available and peak_prior > 0
            if (
                peak_recent is not None
                and peak_prior is not None
                and peak_prior > 0
                and np.isfinite(peak_recent)
                and np.isfinite(peak_prior)
            ):
                ratio = peak_recent / peak_prior
                p = seasonal_anchor * ratio
                if np.isfinite(p) and p >= 0:
                    prediction = p
                else:
                    prediction = seasonal_anchor
            else:
                prediction = seasonal_anchor

        # Final fallback (covers gap_days <= 0 or any unhandled case)
        if prediction is None:
            prediction = seasonal_anchor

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
