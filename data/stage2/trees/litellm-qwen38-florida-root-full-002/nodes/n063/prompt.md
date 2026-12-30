# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n063. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n030-d001", "hypothesis": "Using the mean of all prior-year values within ±14 days of the target's prior-year date is more robust than the single nearest value, reducing sensitivity to exact week alignment when the flu peak spans multiple weeks. This should reduce variance in the 7 long-lag forecasts.", "implementation_instructions": "Read history.csv and task.json. Compute gap. If gap <= 28: prediction = last_value. If gap > 28: compute prior_year_target = target_end_date - 365 days. Select all history rows with dates in [prior_year_target - 14 days, prior_year_target + 14 days]. If at least one row exists: prediction = mean of their admissions values. If no rows in window: fall back to the single nearest prior-year value (as in n014). If no prior-year value exists at all: fall back to persistence. Clip to nonnegative. Fallback for empty history: output 0.0. Write to ./working/prediction.json.", "rationale": "The single nearest prior-year value (e.g., 652 on 2023-11-18) is one point in what may be a multi-week peak; the short_lag calendar_rows show 2023-11-11 (462) and 2023-11-25 (701) bracketing it, indicating the peak spans at least 3 weeks. A window mean captures the local level better.", "title": "Windowed prior-year seasonal anchor", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2023-04-29"], "expected": "Long-lag branch taken; the anchor window is [2023-11-02, 2023-11-30]; 2023-11-18 (652) falls inside this window; forecast is the mean of all history values in that window (≥1 value), not 652 multiplied by any ratio."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 423.37955721995814. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Season-over-season ratio adjustment for long-lag Florida influenza forecasts.

Mechanism:
  - If gap (target_end_date - last_observed_date) <= 28 days: use persistence
    (last observed value), because the current season's trajectory is captured
    by recent data.
  - If gap > 28 days:
    1. Assign each observation to a flu season (Oct-Apr grouping):
       season = year of (date if month >= 9 else date - 1 year)
    2. Find the two most recent distinct seasons present in the data.
    3. Compute peak_current = max admissions in the most recent season;
       peak_prior = max admissions in the prior season.
    4. ratio = peak_current / peak_prior.
    5. Find the nearest prior-year value to target_end_date (seasonal anchor).
    6. forecast = seasonal_anchor * ratio.

Rationale: The parent's raw prior-year seasonal anchor (e.g., 652) can
over- or under-predict when the current season is running at a different
intensity than the prior one. Multiplying by the ratio of consecutive
season peaks adjusts for this year-over-year change in flu severity.

Fallbacks:
  - Fewer than 2 rows: output 0.0.
  - Fewer than 2 distinct seasons: use persistence.
  - peak_prior == 0: use persistence.

No training, randomness, or network access required. Runtime is trivial.
"""

import json
import os
import math
import pandas as pd


def assign_season(date):
    """Assign a date to its flu season (Oct-Apr grouping)."""
    if date.month >= 9:
        return date.year
    else:
        return date.year - 1


def main():
    # Read input
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    if os.path.exists(history_path):
        df = pd.read_csv(history_path)
    else:
        df = pd.DataFrame(columns=["date", "admissions"])

    # Fallback: if history is empty or missing admissions column, output 0
    if df.empty or "admissions" not in df.columns:
        prediction = 0.0
    else:
        # Parse dates and coerce admissions to float
        df["date"] = pd.to_datetime(df["date"])
        df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

        # Sort by date and drop nonfinite rows
        df = df.sort_values("date").reset_index(drop=True)
        df = df.dropna(subset=["date", "admissions"])
        df = df[df["admissions"].apply(math.isfinite)]

        if df.empty or len(df) < 2:
            prediction = 0.0
        else:
            # Compute last_date and last_value
            last_date = df["date"].iloc[-1]
            last_value = float(df["admissions"].iloc[-1])

            # Compute gap in days
            gap = (target_end_date - last_date).days

            if gap <= 28:
                # Persistence: use last observed value
                prediction = last_value
            else:
                # Long-lag branch: season-over-season ratio adjustment
                # Assign each row to a flu season
                df["season"] = df["date"].apply(assign_season)

                # Get unique seasons sorted
                seasons = sorted(df["season"].unique())

                if len(seasons) < 2:
                    # Fallback to persistence
                    prediction = last_value
                else:
                    # Two most recent seasons
                    current_season = seasons[-1]
                    prior_season = seasons[-2]

                    # Compute peaks
                    peak_current = float(
                        df[df["season"] == current_season]["admissions"].max()
                    )
                    peak_prior = float(
                        df[df["season"] == prior_season]["admissions"].max()
                    )

                    if peak_prior == 0:
                        # Fallback to persistence
                        prediction = last_value
                    else:
                        ratio = peak_current / peak_prior

                        # Find the nearest prior-year value to target_end_date
                        candidate = target_end_date - pd.Timedelta(days=365)
                        distances = (df["date"] - candidate).abs()
                        min_dist = distances.min()
                        candidates = df[distances == min_dist]
                        # Break ties by earlier date
                        best_row = candidates.sort_values("date").iloc[0]
                        seasonal_anchor = float(best_row["admissions"])

                        prediction = seasonal_anchor * ratio

            # Clip to nonnegative
            prediction = max(0.0, prediction)

    # Ensure it's finite
    if not math.isfinite(prediction):
        prediction = 0.0

    # Write output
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
