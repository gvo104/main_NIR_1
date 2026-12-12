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
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 516.0285714285715, "summary": "Primary signal is the most recent observed level. Expected effect: short 14d forecast continues latest value; plausible for short_lag. Assumption: the last week is close to target week and no sudden | Latest observation persistence for weekly CA influenza hospital admissions.\n\nMechanism:\n- If the gap between the last observed date and target_end_date is <= 28 days,\n  output the last observed admi"}, {"node_id": "n006", "status": "PASS", "mae": 584.6957723266213, "summary": "The current season's intensity relative to the prior year at the same calendar position is a stable ratio that can scale the prior-year target-week value to predict the current target. Expected effe | Seasonal ratio scaling for weekly CA influenza hospital admissions.\n\nMechanism:\n- For short-lag origins (last observation within 28 days of target_end_date):\n  Compute a seasonal intensity ratio by "}, {"node_id": "n014", "status": "PASS", "mae": 516.0285714285715, "summary": "The parent's individual-week ratio mechanism (median of up to 3 ratios) is too noisy for weekly flu admissions, which have high week-to-week variance. Reverting short-lag to persistence (last observ | Persistence short-lag, seasonal naive long-lag for weekly CA influenza hospital admissions.\n\nMechanism:\n- For short-lag origins (last observation within 28 days of target_end_date):\n  Use persistenc"}, {"node_id": "n031", "status": "PASS", "mae": 544.0285714285715, "summary": "For long-lag origins, a single nearest prior-year same-week value can be an atypical seasonal peak. Using the median of all available same-week observations across prior years at the target calendar | Long-lag multi-year same-week seasonal median for weekly CA influenza hospital admissions.\n\nMechanism:\n- For short-lag origins (last observation within 28 days of target_end_date):\n  Use persistence"}]
```

# Selected parent result

```json
{"mae": 544.0285714285715, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Long-lag multi-year same-week seasonal median for weekly CA influenza hospital admissions.

Mechanism:
- For short-lag origins (last observation within 28 days of target_end_date):
  Use persistence - the last observed admissions value as the forecast.
- For long-lag origins (>28 days): build a candidate set by iterating k=1,2,...
  computing candidate_date = target_end_date - 364*k, and for each candidate date
  finding the nearest history row within 7 days (earlier date wins ties). Include
  the admissions value if found. Stop when candidate_date is earlier than the
  first history date. Prediction = median of all candidate admissions (average of
  two middle values for even count).
  If candidate set is empty, fall back to nearest prior-year target within 7 days;
  if that is missing, use median of all admissions; if history is empty, 0.
- Clip to finite nonnegative.

Applicability: Best when the last observation is close to the target date
(persistence captures recent level) or when multiple prior-year same-week
observations are available (median provides a more stable seasonal level than
a single year's value, reducing sensitivity to atypical peaks).

Deviation from instructions: None. Implements the direction exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_obs(df, target_date, max_days=7):
    """Find the observation in df closest to target_date within max_days.
    Returns (value, found) tuple. Uses earlier date for ties (df is sorted ascending).
    """
    date_diffs = (df["date"] - target_date).abs()
    min_diff_pos = int(date_diffs.values.argmin())
    min_diff = date_diffs.iloc[min_diff_pos]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df["admissions"].iloc[min_diff_pos]), True
    return None, False


def main():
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
            # Short-lag: persistence
            prediction = last_value
        else:
            # Long-lag: multi-year same-week seasonal median
            first_date = df["date"].iloc[0]
            candidates = []
            k = 1
            while True:
                candidate_date = target_end_date - pd.Timedelta(days=364 * k)
                if candidate_date < first_date:
                    break
                val, found = find_nearest_obs(df, candidate_date, max_days=7)
                if found and val is not None:
                    candidates.append(val)
                k += 1

            if candidates:
                prediction = float(np.median(candidates))
            else:
                # Fallback: nearest prior-year target within 7 days
                prior_year_target = target_end_date - pd.Timedelta(days=364)
                prior_val, found = find_nearest_obs(df, prior_year_target, max_days=7)
                if found and prior_val is not None:
                    prediction = prior_val
                else:
                    prediction = float(df["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
