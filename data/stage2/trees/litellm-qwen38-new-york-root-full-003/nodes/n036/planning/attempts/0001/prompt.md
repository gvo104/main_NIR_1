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
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 349.74285714285713, "summary": "The most recent observation captures current level and short-term momentum; most accurate when gap to target is small (short lag, ≤21 days). | Recent Level (last observed value) forecasting for weekly NY influenza hospital admissions.\n\nMechanism:\n- Short lag (gap <= 21 days): forecast = last observed admissions.\n- Medium lag (22-60 days): "}, {"node_id": "n007", "status": "PASS", "mae": 306.69714285714286, "summary": "Blending the recent level with the seasonal analogue at the target date hedges between 'the current epidemic level persists' and 'last year's pattern repeats.' For short lags a 50/50 blend is balanc | Weighted Seasonal Blend forecasting for weekly NY influenza hospital admissions.\n\nMechanism:\n- Compute gap_days between last observation and target_end_date.\n- Find seasonal_analogue_target: the obs"}, {"node_id": "n017", "status": "PASS", "mae": 294.67, "summary": "When gap_days > 120, the latest observations are from a completed seasonal episode and the parent's 30% recent-mean component can overstate a mid-winter target. Replacing that recent mean with the p | Off-season reset for long lags in weekly NY influenza hospital admissions forecasting.\n\nMechanism:\n- Compute gap_days between last observation and target_end_date.\n- If gap_days <= 120: retain paren"}, {"node_id": "n036", "status": "PASS", "mae": 299.7771428571429, "summary": "When the prior-year epidemic was rising or falling at the target week, the single seasonal-analogue value understates or overstates the expected level 2 weeks later. Projecting the seasonal slope fo | Seasonal trajectory projection for short lag in weekly NY influenza hospital admissions forecasting.\n\nMechanism:\n- Compute gap_days between last observation and target_end_date.\n- If gap_days <= 21 "}]
```

# Selected parent result

```json
{"mae": 299.7771428571429, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Seasonal trajectory projection for short lag in weekly NY influenza hospital admissions forecasting.

Mechanism:
- Compute gap_days between last observation and target_end_date.
- If gap_days <= 21 (short lag):
  1. Find seasonal_analogue = admissions at row closest to (target_end_date - 364d) within 21 days, ties to earlier date.
  2. Find earlier_seasonal = admissions at row closest to (target_end_date - 378d) within 21 days, ties to earlier date.
  3. If earlier_seasonal found: seasonal_slope = seasonal_analogue - earlier_seasonal;
     adjusted_seasonal = max(0, seasonal_analogue + 0.5 * seasonal_slope);
     forecast = 0.5 * last_obs + 0.5 * adjusted_seasonal.
  4. If earlier_seasonal not found: forecast = 0.5 * last_obs + 0.5 * seasonal_analogue (parent behavior).
  5. If seasonal_analogue not found: forecast = last_obs.
- If 21 < gap_days <= 60: parent logic (blend recent mean with seasonal analogue).
- If 60 < gap_days <= 120: parent logic (0.7 seasonal + 0.3 recent mean).
- If gap_days > 120: off-season reset (parent logic).

Rationale: When the prior-year epidemic was rising or falling at the target week,
the single seasonal-analogue value understates or overstates the expected level 2 weeks later.
Projecting the seasonal slope forward by half a week captures this trend and should reduce
MAE on the short-lag origins where the seasonal is in a trend phase.

Control check: gap=14, seasonal_analogue=178 (2023-11-25), earlier_seasonal=88 (2023-11-11),
seasonal_slope=90, adjusted_seasonal=223, forecast=0.5*55+0.5*223=139.0.
"""

import json
import os
import pandas as pd
import numpy as np


def find_closest_within(df, target_date, max_days=21):
    """Find the row closest to target_date within max_days. Ties broken by earlier date.
    Returns the admissions value or None if no row is within range."""
    diffs = (df["date"] - target_date).abs()
    mask = diffs <= pd.Timedelta(days=max_days)
    if not mask.any():
        return None
    min_diff = diffs[mask].min()
    candidates = df[mask & (diffs == min_diff)]
    return candidates.sort_values("date").iloc[0]["admissions"]


def find_closest_overall(df, target_date):
    """Find the row closest to target_date without distance constraint. Ties broken by earlier date."""
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    candidates = df[diffs == min_diff]
    return candidates.sort_values("date").iloc[0]["admissions"]


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Handle empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])
    gap_days = (target_end_date - last_date).days

    target_value = None  # For NaN safety fallback

    if gap_days <= 21:
        # Short lag: seasonal trajectory projection
        if len(df) < 2:
            forecast = last_obs
        else:
            # Step 1: Find seasonal analogue
            seasonal_analogue_date = target_end_date - pd.Timedelta(days=364)
            seasonal_analogue = find_closest_within(
                df, seasonal_analogue_date, max_days=21
            )

            if seasonal_analogue is None:
                forecast = last_obs
            else:
                seasonal_analogue = float(seasonal_analogue)

                # Step 2: Find earlier seasonal
                earlier_seasonal_date = target_end_date - pd.Timedelta(days=378)
                earlier_seasonal = find_closest_within(
                    df, earlier_seasonal_date, max_days=21
                )

                if earlier_seasonal is not None:
                    # Step 3: Project seasonal slope forward by half a week
                    earlier_seasonal = float(earlier_seasonal)
                    seasonal_slope = seasonal_analogue - earlier_seasonal
                    adjusted_seasonal = max(
                        0.0, seasonal_analogue + 0.5 * seasonal_slope
                    )
                    forecast = 0.5 * last_obs + 0.5 * adjusted_seasonal
                else:
                    # Step 4: Parent behavior when earlier_seasonal not found
                    forecast = 0.5 * last_obs + 0.5 * seasonal_analogue
    elif gap_days <= 60:
        # Medium lag: parent logic
        analogue_date = target_end_date - pd.Timedelta(days=364)
        seasonal_analogue_target = find_closest_within(df, analogue_date, max_days=21)

        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.5 * recent_mean + 0.5 * float(seasonal_analogue_target)
        else:
            forecast = recent_mean
    elif gap_days <= 120:
        # Long lag (61-120): parent logic
        analogue_date = target_end_date - pd.Timedelta(days=364)
        seasonal_analogue_target = find_closest_within(df, analogue_date, max_days=21)

        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.7 * float(seasonal_analogue_target) + 0.3 * recent_mean
        else:
            # Fallback: closest overall row
            fallback_value = find_closest_overall(df, analogue_date)
            forecast = float(fallback_value)
    else:
        # gap_days > 120: off-season reset (parent logic)
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        base_analogue_date = last_date - pd.Timedelta(days=364)

        target_value = find_closest_within(df, target_analogue_date, max_days=21)
        base_value = find_closest_within(df, base_analogue_date, max_days=21)

        if target_value is not None:
            if base_value is not None:
                forecast = 0.85 * float(target_value) + 0.15 * float(base_value)
            else:
                forecast = 0.95 * float(target_value) + 0.05 * last_obs
        else:
            # Fallback: closest overall row to target_end_date - 364d
            fallback_value = find_closest_overall(df, target_analogue_date)
            if fallback_value is not None:
                forecast = float(fallback_value)
            else:
                n = min(3, len(df))
                forecast = float(df["admissions"].iloc[-n:].mean())

    # Ensure finite: if NaN, use target_value if available, else 0
    if not np.isfinite(forecast):
        if target_value is not None and np.isfinite(float(target_value)):
            forecast = float(target_value)
        else:
            forecast = 0.0

    # Clip to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```
