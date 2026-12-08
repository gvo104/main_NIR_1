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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 11319.080996269768, "summary": "During the autumn rise phase, admissions grow approximately exponentially. Fitting a log-linear trend to the most recent 8 observations and projecting 1-2 weeks forward captures the momentum. Expect | Log-Linear Trend Extrapolation for weekly US influenza hospital admissions.\n\nMechanism: Fits OLS log(y) = a + b*t on the last N=min(8, len) observations,\nthen projects h weeks forward where h is com"}, {"node_id": "n007", "status": "PASS", "mae": 6252.4585336739165, "summary": "The ratio of recent admissions to their own 52-week-prior seasonal reference captures whether the current flu season is running stronger or weaker than last year. Multiplying the target's seasonal r | Seasonal Ratio with Recency Adjustment for weekly US influenza hospital admissions.\n\nMechanism:\n- Computes the seasonal reference for the target week (target_end_date - 364 days).\n- For short-lag or"}, {"node_id": "n016", "status": "PASS", "mae": 6759.384960624923, "summary": "Averaging the year-over-year ratio over the last 3 observations reduces estimation noise compared to the parent's single-observation ratio, yielding lower MAE on the 28 short-lag origins where weekl | Smoothed multi-observation seasonal ratio for weekly US influenza hospital admissions.\n\nMechanism:\n- Computes the seasonal reference for the target week (target_end_date - 364 days).\n- For short-lag"}, {"node_id": "n034", "status": "PASS", "mae": 4814.37700838645, "summary": "The single most recent year-over-year ratio is the strongest seasonal signal; averaging over 3 observations dilutes it. Reverting to the single-ratio mechanism with a wider clip [0.3, 3.0] should re | Single most-recent year-over-year seasonal ratio for weekly US influenza hospital admissions.\n\nMechanism:\n- Computes the seasonal reference S_target for the target week (target_end_date - 364 days)\n"}]
```

# Selected parent result

```json
{"mae": 4814.37700838645, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Single most-recent year-over-year seasonal ratio for weekly US influenza hospital admissions.

Mechanism:
- Computes the seasonal reference S_target for the target week (target_end_date - 364 days)
  using nearest-observation search within ±14 days (expanding to ±28 if needed).
- For short-lag origins (h <= 4 weeks): takes the single most recent observation,
  computes its 52-week-prior reference (obs_date - 364 days) using the same
  nearest-value search, computes ratio = obs_value / ref_value, clips to [0.3, 3.0],
  and sets prediction = S_target * ratio.
- For long-lag origins (h > 4 weeks): uses S_target directly (pure seasonal naive).

Applicability:
- Best for origins where the last observation is within ~4 weeks of the target
  and a valid 52-week-prior reference exists in the history.
- The single-ratio mechanism captures the dominant seasonal signal without
  dilution from older observations that may reflect different seasonal phases.

Fallback hierarchy:
1. If S_target not found within ±14 days, try ±28 days.
2. If still not found, use mean of observations in target month ± 1 month.
3. If that subset is empty, use overall mean.
4. If ref_value for the last observation is not found or is zero, fall back to S_target.
5. If S_target is zero or not found, use overall mean.
6. Ensure prediction is finite and nonnegative.

Deviation from direction: None. Implemented as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_value(df, target_date, window_days=14):
    """
    Find the value in df closest to target_date within window_days.
    Returns None if no observation exists within the window.
    """
    lower = target_date - pd.Timedelta(days=window_days)
    upper = target_date + pd.Timedelta(days=window_days)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    subset = df[mask]
    if len(subset) == 0:
        return None
    diffs = (subset["date"] - target_date).abs()
    idx = diffs.idxmin()
    return float(subset.loc[idx, "admissions"])


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_value = float(df["admissions"].iloc[-1])

        h = (target_end_date - last_obs_date).days / 7.0

        # Compute S_target (seasonal reference for target week)
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        S_target = find_nearest_value(df, seasonal_target_date, window_days=14)

        if S_target is None:
            S_target = find_nearest_value(df, seasonal_target_date, window_days=28)

        if S_target is not None and S_target > 0:
            if h <= 4:
                # Short-lag: single most recent YoY ratio
                obs_date = last_obs_date
                obs_value = last_obs_value

                # 52-week-prior reference date
                ref_date = obs_date - pd.Timedelta(days=364)
                ref_value = find_nearest_value(df, ref_date, window_days=14)

                if ref_value is not None and ref_value > 0:
                    ratio = obs_value / ref_value
                    ratio = float(np.clip(ratio, 0.3, 3.0))
                    prediction = S_target * ratio
                else:
                    # ref_value not found or zero: fall back to S_target
                    prediction = S_target
            else:
                # Long-lag: pure seasonal naive
                prediction = S_target
        else:
            # Fallback: mean of observations in same month ± 1 month as target
            target_month = target_end_date.month
            months_in_range = {
                ((target_month - 2) % 12) + 1,
                target_month,
                (target_month % 12) + 1,
            }
            month_mask = df["date"].dt.month.isin(months_in_range)
            subset = df[month_mask]
            if len(subset) > 0:
                prediction = float(subset["admissions"].mean())
            else:
                prediction = float(df["admissions"].mean())

    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
