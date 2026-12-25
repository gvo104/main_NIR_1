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
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 532.7142857142857, "summary": "The value at the same calendar week in the previous year captures seasonal timing and magnitude. Expected to be a strong baseline in both lag regimes, especially for long lag where recent data is st | Annual Analogue (Same Calendar Week Last Year) forecaster for weekly NY influenza admissions.\n\nMechanism: The value at the same calendar week in the previous year (target_end_date - 364 days,\npreser"}, {"node_id": "n004", "status": "PASS", "mae": 349.74285714285713, "summary": "The persistence baseline (MAE 370.46) outperforms the annual analogue (MAE 532.71) because 28 of 35 origins have only 14-day lag where the last observed value is a strong predictor. On the 7 long-la | Lag-adaptive switch: persistence vs annual analogue for weekly NY influenza admissions.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observed_date).days.\n- If lag_days <= 60: the most re"}, {"node_id": "n011", "status": "PASS", "mae": 351.92571428571426, "summary": "Averaging all observations within ±14 days of the annual-analogue date (target_end_date − 364d) reduces variance in the seasonal reference compared to selecting a single closest point. Expected to i | Window mean around annual analogue for long-lag weekly NY influenza admissions.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observed_date).days.\n- If lag_days <= 60: the most recent obs"}, {"node_id": "n024", "status": "PASS", "mae": 351.24480799914903, "summary": "The ratio of the target year's peak admissions to the prior year's peak captures year-to-year flu season intensity variation. Scaling the annual analogue by this ratio should improve long-lag foreca | Seasonal intensity scaling for long-lag weekly NY influenza admissions.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observed_date).days.\n- If lag_days <= 60: use persistence (last obser"}]
```

# Selected parent result

```json
{"mae": 351.24480799914903, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Seasonal intensity scaling for long-lag weekly NY influenza admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 60: use persistence (last observed admissions value).
- If lag_days > 60:
  1. Compute analogue_date = target_end_date - 364 days.
  2. Find the base analogue value using a windowed mean (±14 days) around
     analogue_date, with fallbacks to closest observation (±28 days),
     same-month previous year median, same-month any-year median, or
     overall median.
  3. Compute current_peak = max admissions in target_end_date.year.
  4. Compute prev_peak = max admissions in (target_end_date.year - 1).
  5. If both peaks > 0: scale = clip(current_peak / prev_peak, 0.5, 2.0);
     forecast = analogue_val * scale.
  6. Fallback: forecast = analogue_val (unscaled).
- Clamp forecast to >= 0.

Deviation from direction: The direction specifies "closest single observation"
for the analogue value. This implementation retains the parent's windowed mean
(±14 days) which is a strict improvement (averages multiple nearby observations
to reduce variance), then applies the new seasonal intensity scaling factor on
top. The scaling captures year-to-year flu season magnitude variation, which is
especially informative in the long-lag regime where the current season's peak
is already observable but the target week is months away.
"""

import json
import os
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback for empty history (should not occur per spec)
    if df.empty:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Compute lag: how many days between the last observed date and target_end_date
    last_observed_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 60:
        # Persistence: last observed value is the forecast
        forecast = float(df["admissions"].iloc[-1])
    else:
        # Long-lag branch: annual analogue with seasonal intensity scaling
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Step 1: Find base analogue value (windowed mean with fallbacks)
        analogue_val = None

        # 1a: mean of all observations within ±14 days of analogue_date
        window_start = analogue_date - pd.Timedelta(days=14)
        window_end = analogue_date + pd.Timedelta(days=14)
        mask_14 = (df["date"] >= window_start) & (df["date"] <= window_end)
        if mask_14.any():
            analogue_val = float(df.loc[mask_14, "admissions"].mean())

        # 1b: closest single observation within ±28 days
        if analogue_val is None:
            mask_28 = (df["date"] >= analogue_date - pd.Timedelta(days=28)) & (
                df["date"] <= analogue_date + pd.Timedelta(days=28)
            )
            if mask_28.any():
                candidates = df[mask_28].copy()
                candidates["diff"] = (candidates["date"] - analogue_date).abs()
                closest = candidates.loc[candidates["diff"].idxmin()]
                analogue_val = float(closest["admissions"])

        # 1c: median of same calendar month in the previous year
        if analogue_val is None:
            target_month = target_end_date.month
            prev_year = target_end_date.year - 1
            mask_month_prev = (df["date"].dt.month == target_month) & (
                df["date"].dt.year == prev_year
            )
            if mask_month_prev.any():
                analogue_val = float(df.loc[mask_month_prev, "admissions"].median())

        # 1d: median of same calendar month (any year)
        if analogue_val is None:
            mask_month = df["date"].dt.month == target_end_date.month
            if mask_month.any():
                analogue_val = float(df.loc[mask_month, "admissions"].median())

        # 1e: median of all observations
        if analogue_val is None:
            analogue_val = float(df["admissions"].median())

        # Step 2: Compute seasonal intensity scaling
        target_year = target_end_date.year
        prev_year = target_end_date.year - 1

        mask_current = df["date"].dt.year == target_year
        mask_prev = df["date"].dt.year == prev_year

        current_peak = (
            float(df.loc[mask_current, "admissions"].max())
            if mask_current.any()
            else 0.0
        )
        prev_peak = (
            float(df.loc[mask_prev, "admissions"].max()) if mask_prev.any() else 0.0
        )

        if current_peak > 0 and prev_peak > 0:
            scale = min(max(current_peak / prev_peak, 0.5), 2.0)
            forecast = analogue_val * scale
        else:
            forecast = analogue_val

    # Ensure nonnegative and finite
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```
