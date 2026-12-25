# Planning contract

Select K independently implementable directions for the supplied parent. Base the selection on the released data, the parent's code and aggregate score, and the ancestor path. A score difference is evidence about overall performance, not about why or on which dates a method failed.

For a successful parent, compare plausible predictive signals and assumptions before selecting the directions. Ask what information the parent discards and which methods could use it at the measured lead times. Prefer alternatives whose core forecast mechanisms differ when supported by the inputs. A change to a window, weight, or switch between the same estimates is a refinement. Retain refinements with a concrete expected benefit. For a failed parent, propose repairs to the failing operation that preserve its interface and intended method.

Use only rows released by the issue date. Resolve dates and horizons on the calendar. For a learned method, state how historical training features match the information and horizon available at forecast time. Provide a fallback for missing prerequisites, including zero denominators whenever relevant.

Each direction must use one supplied fixed input as its check. Use its case ID and list one to three distinct observation dates shown in its recent or calendar rows. These dates must be available to the forecast on that input. State the expected branch or a verifiable result on that case. Use the actual dates and values in the supplied cases. Prefer a branch or invariant when exact forecast arithmetic is cumbersome. Do not invent a separate dated example.

Return only one JSON object with the top-level key "directions" containing exactly K elements. Each element must have exactly the following fields:

```json
{
  "title": "<short name>",
  "hypothesis": "<signal, expected effect and when>",
  "rationale": "<one observation from the supplied context>",
  "implementation_instructions": "<steps, required inputs and fallback>",
  "check": {
    "case_id": "<short_lag or long_lag>",
    "observation_dates": ["<YYYY-MM-DD from that case>"],
    "expected": "<one short statement of branch or expected result>"
  }
}
```

Keep the directions concise. Each text field has a 3000-character limit, except titles (120) and the check expectation (400). Output the final object directly, without a Markdown fence.

K = 2

# Task

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released inputs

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

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 349.74285714285713, "summary": "The most recent observation captures current level and short-term momentum; most accurate when gap to target is small (short lag, ≤21 days). | Recent Level (last observed value) forecasting for weekly NY influenza hospital admissions.\n\nMechanism:\n- Short lag (gap <= 21 days): forecast = last observed admissions.\n- Medium lag (22-60 days): "}, {"node_id": "n007", "status": "PASS", "mae": 306.69714285714286, "summary": "Blending the recent level with the seasonal analogue at the target date hedges between 'the current epidemic level persists' and 'last year's pattern repeats.' For short lags a 50/50 blend is balanc | Weighted Seasonal Blend forecasting for weekly NY influenza hospital admissions.\n\nMechanism:\n- Compute gap_days between last observation and target_end_date.\n- Find seasonal_analogue_target: the obs"}, {"node_id": "n016", "status": "PASS", "mae": 351.97406535551795, "summary": "For gap_days <= 21, the prior-year change from the week matching the latest observation to the target week can capture seasonal ramp. Scaling the current last observation by that prior-year ratio an | Prior-year growth scaling for short lags in weekly NY influenza hospital admissions forecasting.\n\nMechanism:\n- Compute gap_days between last observation and target_end_date.\n- If gap_days <= 21 (sho"}, {"node_id": "n035", "status": "PASS", "mae": 344.40454154599416, "summary": "For gaps exceeding 100 days, recent observations come from a completely different season (e.g., spring peak vs. fall target), making them a poor level estimator. Increasing the seasonal analogue wei | Heavier seasonal analogue weight for long lags in weekly NY influenza hospital admissions forecasting.\n\nMechanism:\n- Compute gap_days between last observation and target_end_date.\n- If gap_days <= 2"}]
```

# Selected parent result

```json
{"mae": 344.40454154599416, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Heavier seasonal analogue weight for long lags in weekly NY influenza hospital admissions forecasting.

Mechanism:
- Compute gap_days between last observation and target_end_date.
- If gap_days <= 21 (short lag):
  - last = last admissions value
  - target_value = admissions at the row closest to (target_end_date - 364d) within 21 days (ties → earlier)
  - base_value = admissions at the row closest to (last_date - 364d) within 21 days (ties → earlier)
  - If target_value is None: forecast = last
  - Else if base_value is None or base_value <= 0: forecast = 0.5*last + 0.5*target_value
  - Else: ratio = target_value / base_value; bounded = clip(ratio, 0.5, 3.0)
    forecast = 0.5 * (last * bounded) + 0.5 * target_value
- If 21 < gap_days <= 60 (medium lag):
  - 50/50 blend of mean of last 3 and seasonal analogue
- If 60 < gap_days <= 100:
  - 80/20 blend favoring seasonal analogue over mean of last 3
- If gap_days > 100 (long lag):
  - 90/10 blend favoring seasonal analogue over mean of last 3
- If seasonal_analogue_target is None in medium/long branches: forecast = mean(last 3)
- All forecasts clipped to nonnegative, NaN → 0.

Rationale: For gaps exceeding 100 days, recent observations come from a completely different
season (e.g., spring peak vs. fall target), making them a poor level estimator. Increasing
the seasonal analogue weight from 0.7 to 0.9 reduces the influence of the irrelevant recent
mean and anchors the forecast to the prior-year same-period level. For the intermediate band
(60-100 days), a moderate increase to 0.8 provides a smooth transition.
"""

import json
import os
import pandas as pd
import numpy as np


def find_closest(df, target_date, max_days=21):
    """Find the row in df closest to target_date within max_days. Ties → earlier date."""
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    if min_diff > pd.Timedelta(days=max_days):
        return None
    # Get all rows within max_days
    candidates = df[diffs <= pd.Timedelta(days=max_days)]
    # Among candidates, find the minimum absolute difference
    cand_diffs = (candidates["date"] - target_date).abs()
    min_cand_diff = cand_diffs.min()
    # Among those with minimum absolute diff, pick the earliest date
    tied = candidates[cand_diffs == min_cand_diff]
    earliest_idx = tied["date"].idxmin()
    return float(df.loc[earliest_idx, "admissions"])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    # Find seasonal analogue target
    analogue_date = target_end_date - pd.Timedelta(days=364)
    diffs = (df["date"] - analogue_date).abs()
    idx = diffs.idxmin()
    min_diff = diffs.loc[idx]

    if min_diff <= pd.Timedelta(days=21):
        seasonal_analogue_target = float(df["admissions"].iloc[idx])
    else:
        seasonal_analogue_target = None

    # Branch based on gap_days
    if gap_days <= 21:
        last_obs = float(df["admissions"].iloc[-1])

        # target_value: closest to (target_end_date - 364d) within 21d, ties → earlier
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        target_value = find_closest(df, target_analogue_date, max_days=21)

        if target_value is None:
            forecast = last_obs
        else:
            # base_value: closest to (last_date - 364d) within 21d, ties → earlier
            base_analogue_date = last_date - pd.Timedelta(days=364)
            base_value = find_closest(df, base_analogue_date, max_days=21)

            if base_value is None or base_value <= 0:
                forecast = 0.5 * last_obs + 0.5 * target_value
            else:
                ratio = target_value / base_value
                bounded = float(np.clip(ratio, 0.5, 3.0))
                forecast = 0.5 * (last_obs * bounded) + 0.5 * target_value
    elif gap_days <= 60:
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.5 * recent_mean + 0.5 * seasonal_analogue_target
        else:
            forecast = recent_mean
    elif gap_days <= 100:
        # Medium-long lag: 80/20 blend favoring seasonal analogue
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.8 * seasonal_analogue_target + 0.2 * recent_mean
        else:
            forecast = recent_mean
    else:
        # Long lag (>100 days): 90/10 blend favoring seasonal analogue
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.9 * seasonal_analogue_target + 0.1 * recent_mean
        else:
            forecast = recent_mean

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```
