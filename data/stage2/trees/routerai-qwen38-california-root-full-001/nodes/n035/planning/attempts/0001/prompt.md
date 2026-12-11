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
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 516.0285714285715, "summary": "Primary signal is the most recent observed level. Expected effect: short 14d forecast continues latest value; plausible for short_lag. Assumption: the last week is close to target week and no sudden | Latest observation persistence for weekly CA influenza hospital admissions.\n\nMechanism:\n- If the gap between the last observed date and target_end_date is <= 28 days,\n  output the last observed admi"}, {"node_id": "n007", "status": "PASS", "mae": 479.8421768707483, "summary": "Weekly influenza admissions during the rising phase exhibit positive momentum; a linear trend fitted to the last 6 weeks extrapolated to the target date captures this acceleration that pure persiste | Linear trend extrapolation blended with persistence for weekly CA influenza\nhospital admissions.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observed_date).days.\n- If lag_days <= 28 (sh"}, {"node_id": "n016", "status": "PASS", "mae": 498.83968511441117, "summary": "Influenza admissions grow approximately exponentially during the rising phase. A log-linear fit on log(1+y) captures this acceleration, producing higher predictions than the parent's linear blend wh | Log-linear trend extrapolation blended with persistence for weekly CA influenza\nhospital admissions (short-lag branch), with prior-year same-week for long lag.\n\nMechanism:\n- Compute lag_days = (targ"}, {"node_id": "n035", "status": "PASS", "mae": 498.83968511441117, "summary": "When the current season's level at the last observed calendar point differs from the prior year's level at the same point by a moderate factor (0.5–2.0x), scaling the prior-year target-week value by | Damped seasonal-ratio adjustment for long-lag weekly CA influenza hospital\nadmissions forecasting.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observed_date).days.\n- If lag_days <= 28 ("}]
```

# Selected parent result

```json
{"mae": 498.83968511441117, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Damped seasonal-ratio adjustment for long-lag weekly CA influenza hospital
admissions forecasting.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short lag):
  * Log-linear trend extrapolation blended with persistence (same as parent).
- If lag_days > 28 (long lag):
  1. prior_year_target = target_end_date - 364 days.
     Locate nearest observation to prior_year_target within 7 days.
     If found, base_pred = that observation's value.
     If not found, base_pred = median of all observations.
  2. last_obs_date, last_obs_value = last row in history.
     prior_same_point_date = last_obs_date - 364 days.
     Locate nearest observation to prior_same_point_date within 14 days.
  3. If prior_same_point found and its value > 0:
       ratio = last_obs_value / prior_same_point_value
       If 0.5 <= ratio <= 2.0: prediction = base_pred * ratio
       Else: prediction = base_pred
     If prior_same_point not found or value <= 0: prediction = base_pred
- Clamp final prediction to [0, inf].

Applicability: When the current season's level at the last observed calendar
point differs from the prior year's level at the same point by a moderate
factor (0.5–2.0x), scaling the prior-year target-week value by that ratio
corrects for inter-season intensity differences. The damped ratio gate
prevents extreme ratios (e.g., 5.8x) from distorting the forecast, leaving
those cases at the prior-year base.

Deviation from parent: Adds the damped seasonal-ratio adjustment in the
long-lag branch. The short-lag branch remains identical to the parent.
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
            # Short lag: log-linear trend blended with persistence
            window_size = min(6, n)
            window = df.iloc[-window_size:].reset_index(drop=True)
            w_n = len(window)

            if w_n >= 3:
                y_raw = window["admissions"].astype(float).values
                if np.any(y_raw <= 0):
                    prediction = last_value
                else:
                    first_date_in_window = window["date"].iloc[0]
                    x = (
                        (window["date"] - first_date_in_window)
                        .dt.days.astype(float)
                        .values
                    )
                    log1p_y = np.log1p(y_raw)

                    try:
                        coeffs = np.polyfit(x, log1p_y, 1)
                        slope_log = coeffs[0]
                        intercept_log = coeffs[1]

                        if not (np.isfinite(slope_log) and np.isfinite(intercept_log)):
                            raise ValueError("Non-finite coefficients")

                        if slope_log > 0:
                            x_target = (target_end_date - first_date_in_window).days
                            pred_exp = (
                                np.exp(intercept_log + slope_log * x_target) - 1.0
                            )
                            pred_exp = max(0.0, pred_exp)

                            if not np.isfinite(pred_exp):
                                prediction = last_value
                            else:
                                predicted_log = intercept_log + slope_log * x
                                ss_res = np.sum((log1p_y - predicted_log) ** 2)
                                ss_tot = np.sum((log1p_y - np.mean(log1p_y)) ** 2)

                                if ss_tot > 1e-12:
                                    r2 = 1.0 - ss_res / ss_tot
                                else:
                                    r2 = 1.0

                                r2 = max(0.0, min(1.0, r2))
                                w = 0.3 + 0.4 * r2
                                prediction = w * pred_exp + (1.0 - w) * last_value
                        else:
                            prediction = last_value
                    except Exception:
                        prediction = last_value
            else:
                prediction = last_value
        else:
            # Long lag: damped seasonal-ratio adjustment
            # Step 1: Find prior-year target observation
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - prior_year_target).abs()
            min_diff_pos = int(date_diffs.values.argmin())
            min_diff = date_diffs.iloc[min_diff_pos]

            if min_diff <= pd.Timedelta(days=7):
                base_pred = float(df["admissions"].iloc[min_diff_pos])
            else:
                base_pred = float(df["admissions"].median())

            # Step 2: Find prior-year same-point as last observation
            prior_same_point_date = last_date - pd.Timedelta(days=364)
            date_diffs2 = (df["date"] - prior_same_point_date).abs()
            min_diff_pos2 = int(date_diffs2.values.argmin())
            min_diff2 = date_diffs2.iloc[min_diff_pos2]

            if min_diff2 <= pd.Timedelta(days=14):
                prior_same_point_value = float(df["admissions"].iloc[min_diff_pos2])
                if prior_same_point_value > 0:
                    ratio = last_value / prior_same_point_value
                    if 0.5 <= ratio <= 2.0:
                        prediction = base_pred * ratio
                    else:
                        prediction = base_pred
                else:
                    prediction = base_pred
            else:
                prediction = base_pred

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

# Planning diagnostic
{"ancestor_id": "n016", "reason": "repeated_predictions"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
