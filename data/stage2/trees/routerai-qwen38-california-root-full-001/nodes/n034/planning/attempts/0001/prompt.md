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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 516.0285714285715, "summary": "Primary signal is the most recent observed level. Expected effect: short 14d forecast continues latest value; plausible for short_lag. Assumption: the last week is close to target week and no sudden | Latest observation persistence for weekly CA influenza hospital admissions.\n\nMechanism:\n- If the gap between the last observed date and target_end_date is <= 28 days,\n  output the last observed admi"}, {"node_id": "n007", "status": "PASS", "mae": 479.8421768707483, "summary": "Weekly influenza admissions during the rising phase exhibit positive momentum; a linear trend fitted to the last 6 weeks extrapolated to the target date captures this acceleration that pure persiste | Linear trend extrapolation blended with persistence for weekly CA influenza\nhospital admissions.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observed_date).days.\n- If lag_days <= 28 (sh"}, {"node_id": "n016", "status": "PASS", "mae": 498.83968511441117, "summary": "Influenza admissions grow approximately exponentially during the rising phase. A log-linear fit on log(1+y) captures this acceleration, producing higher predictions than the parent's linear blend wh | Log-linear trend extrapolation blended with persistence for weekly CA influenza\nhospital admissions (short-lag branch), with prior-year same-week for long lag.\n\nMechanism:\n- Compute lag_days = (targ"}, {"node_id": "n034", "status": "PASS", "mae": 476.97198253166675, "summary": "Log-linear transformation over-extrapolates during moderate weekly growth typical of CA flu onset; linear OLS on raw admissions produces less aggressive predictions that better match actual week-ove | Linear OLS trend extrapolation blended with persistence for weekly CA influenza\nhospital admissions (short-lag branch), with prior-year same-week for long lag.\n\nMechanism:\n- Compute lag_days = (targ"}]
```

# Selected parent result

```json
{"mae": 476.97198253166675, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Linear OLS trend extrapolation blended with persistence for weekly CA influenza
hospital admissions (short-lag branch), with prior-year same-week for long lag.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short lag):
  * Take the last min(6, n) observations.
  * If any y <= 0 or window size < 3, fall back to persistence (last_value).
  * Otherwise fit y = a + b*x via np.polyfit where x is day-offset from the
    first date in the window.
  * If b > 0:
    - pred_trend = a + b * x_target, clamped to >= 0.
    - Compute R2 of the linear fit (1 - ss_res/ss_tot; fallback R2=1 if ss_tot < 1e-12).
    - Blend weight w = 0.3 + 0.4 * clamp(R2, 0, 1).
    - prediction = w * pred_trend + (1 - w) * last_value.
  * If b <= 0: prediction = last_value.
  * If polyfit raises or produces non-finite values: prediction = last_value.
- If lag_days > 28 (long lag):
  * Use the nearest prior-year same-week observation (target_end_date - 364 days)
    within 7 days; if none found, use the overall median.
- Clamp final prediction to [0, inf].
- Fallback: any exception yields last_value (or 0 if n==0).

Applicability: During moderate weekly growth typical of CA flu onset, a linear
trend on raw admissions produces less aggressive predictions than a log-linear
fit, better matching actual week-over-week increments and reducing MAE on
short-lag origins.

Deviation from parent (n016): Replaces the log-linear fit on log(1+y) in the
short-lag branch with a linear OLS fit on raw admissions. The blend weight
formula and long-lag logic remain identical.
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

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            # Short lag: linear OLS trend blended with persistence
            window_size = min(6, n)
            window = df.iloc[-window_size:].reset_index(drop=True)
            w_n = len(window)

            if w_n >= 3:
                y_raw = window["admissions"].astype(float).values

                if np.any(y_raw <= 0):
                    prediction = last_value
                else:
                    # Day-offsets from the first date in the window
                    first_date_in_window = window["date"].iloc[0]
                    x = (
                        (window["date"] - first_date_in_window)
                        .dt.days.astype(float)
                        .values
                    )

                    try:
                        # Fit y = a + b * x
                        coeffs = np.polyfit(x, y_raw, 1)
                        slope = coeffs[0]
                        intercept = coeffs[1]

                        if not (np.isfinite(slope) and np.isfinite(intercept)):
                            raise ValueError("Non-finite coefficients")

                        if slope > 0:
                            x_target = (target_end_date - first_date_in_window).days
                            pred_trend = intercept + slope * x_target
                            pred_trend = max(0.0, pred_trend)

                            if not np.isfinite(pred_trend):
                                prediction = last_value
                            else:
                                # Compute R2 of the linear fit
                                predicted = intercept + slope * x
                                ss_res = np.sum((y_raw - predicted) ** 2)
                                ss_tot = np.sum((y_raw - np.mean(y_raw)) ** 2)

                                if ss_tot > 1e-12:
                                    r2 = 1.0 - ss_res / ss_tot
                                else:
                                    r2 = 1.0  # trivial case: all values identical

                                # Clamp R2 to [0, 1] for safety
                                r2 = max(0.0, min(1.0, r2))

                                # Blend weight: 0.3 to 0.7
                                w = 0.3 + 0.4 * r2
                                prediction = w * pred_trend + (1.0 - w) * last_value
                        else:
                            # Non-positive slope: use persistence
                            prediction = last_value
                    except Exception:
                        # Fallback if polyfit fails
                        prediction = last_value
            else:
                # Not enough points for a reliable trend
                prediction = last_value
        else:
            # Long lag: prior-year same-week within 7 days, else median
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - prior_year_target).abs()
            min_diff_pos = int(date_diffs.values.argmin())
            min_diff = date_diffs.iloc[min_diff_pos]

            if min_diff <= pd.Timedelta(days=7):
                prediction = float(df["admissions"].iloc[min_diff_pos])
            else:
                prediction = float(df["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
