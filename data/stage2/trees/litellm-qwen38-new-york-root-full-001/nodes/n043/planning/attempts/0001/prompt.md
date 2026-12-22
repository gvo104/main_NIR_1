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
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 392.84272108843527, "summary": "When recent observations show a consistent directional trend (e.g., season onset), a linear fit to the last 6 weeks extrapolated to the target captures momentum better than a static level. Most usef | Linear trend on last 6 weeks, clamped at zero.\n\nMechanism: Fit OLS (y = a + b*x, x=0..k-1) to the last min(6, n) observations.\nExtrapolate to target_end_date via weeks_ahead = (target_end_date - las"}, {"node_id": "n009", "status": "PASS", "mae": 334.0398536576485, "summary": "The flu season repeats in shape but varies in peak intensity year-over-year. Scaling last year's target-week value by the ratio of this year's latest observation to last year's same-week value captu | Seasonal ratio (year-over-year intensity scaling) for weekly NY flu admissions.\n\nMechanism:\n- For short-lag origins (weeks_ahead <= 4): Scale last year's target-week value\n  by the ratio of this yea"}, {"node_id": "n020", "status": "PASS", "mae": 347.101133593362, "summary": "The 2023-24 season is far more intense than 2022-23 (peak 411 vs ~37 at same phase). Pure seasonal naive ignores this interannual shift. A damped ratio (ratio^0.5) partially captures the intensity c | Damped YoY ratio for long-lag origins — weekly NY flu admissions forecasting.\n\nMechanism:\n- For short-lag origins (weeks_ahead <= 4): Scale last year's target-week value\n  by the full ratio of this "}, {"node_id": "n043", "status": "PASS", "mae": 369.0909802851994, "summary": "Using single-week values for the YoY ratio numerator and denominator introduces variance, especially near season onset when weekly counts are low and volatile. Replacing both with 2-week means (mean | Smoothed 2-week YoY ratio for short-lag origins — weekly NY flu admissions forecasting.\n\nMechanism:\n- For short-lag origins (weeks_ahead <= 4): Use a smoothed 2-week YoY ratio.\n  - S_target = admiss"}]
```

# Selected parent result

```json
{"mae": 369.0909802851994, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Smoothed 2-week YoY ratio for short-lag origins — weekly NY flu admissions forecasting.

Mechanism:
- For short-lag origins (weeks_ahead <= 4): Use a smoothed 2-week YoY ratio.
  - S_target = admissions of row closest to (target_end_date - 364 days)
  - Numerator = mean of the last 2 admissions (or last 1 if n < 2)
  - Denominator = mean of admissions from the two rows closest to
    (last_date - 364d) and (second_last_date - 364d)
  - prediction = S_target * (numerator / denominator)
  - Fallback: if either mean is 0 or undefined, use pure seasonal naive (S_target).

- For long-lag origins (weeks_ahead > 4): Use pure seasonal naive (S_target).

Rationale: Single-week YoY ratios are noisy near season onset when weekly
counts are low and volatile. Averaging over 2 weeks in both numerator and
denominator stabilizes the ratio estimate, reducing variance and MAE on
short-lag origins where the ratio is most influential.

Deviation from parent: The parent used only the last observation for the
numerator and a single denominator row. This version uses 2-week means in
both numerator and denominator for improved robustness. For long-lag origins,
the parent used a damped (sqrt) ratio; this direction specifies pure seasonal
naive instead, as the 2-week smoothing is the key innovation for short-lag.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        weeks_ahead = (target_end_date - last_date).days / 7.0

        # S_target: admissions of row closest to target_end_date - 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs_target = (df["date"] - target_last_year).abs()
        idx_target = diffs_target.idxmin()
        S_target = float(df["admissions"].iloc[idx_target])

        if weeks_ahead > 4:
            # Long-lag: pure seasonal naive
            prediction = S_target
        else:
            # Short-lag: smoothed 2-week YoY ratio
            # Numerator: mean of last 2 admissions (or last 1 if n < 2)
            if n >= 2:
                numerator = float(df["admissions"].iloc[-2:].mean())
            else:
                numerator = float(df["admissions"].iloc[-1])

            # Denominator: mean of rows closest to (last_date - 364d) and (second_last_date - 364d)
            last_date_ly = last_date - pd.Timedelta(days=364)
            diffs_1 = (df["date"] - last_date_ly).abs()
            idx_1 = diffs_1.idxmin()
            val_1 = float(df["admissions"].iloc[idx_1])

            if n >= 2:
                second_last_date = df["date"].iloc[-2]
                second_last_date_ly = second_last_date - pd.Timedelta(days=364)
                diffs_2 = (df["date"] - second_last_date_ly).abs()
                idx_2 = diffs_2.idxmin()
                val_2 = float(df["admissions"].iloc[idx_2])
                denominator = (val_1 + val_2) / 2.0
            else:
                denominator = val_1

            if numerator > 0 and denominator > 0:
                prediction = S_target * (numerator / denominator)
            else:
                # Fallback: pure seasonal naive
                prediction = S_target

    # Clamp to nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"path": [{"mae": 334.0398536576485, "node_id": "n009"}, {"mae": 347.101133593362, "node_id": "n020"}, {"mae": 369.0909802851994, "node_id": "n043"}], "reason": "mae_stagnation"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
