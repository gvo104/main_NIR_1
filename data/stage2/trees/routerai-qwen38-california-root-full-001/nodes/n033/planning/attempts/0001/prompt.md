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
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 516.0285714285715, "summary": "Primary signal is the most recent observed level. Expected effect: short 14d forecast continues latest value; plausible for short_lag. Assumption: the last week is close to target week and no sudden | Latest observation persistence for weekly CA influenza hospital admissions.\n\nMechanism:\n- If the gap between the last observed date and target_end_date is <= 28 days,\n  output the last observed admi"}, {"node_id": "n006", "status": "PASS", "mae": 584.6957723266213, "summary": "The current season's intensity relative to the prior year at the same calendar position is a stable ratio that can scale the prior-year target-week value to predict the current target. Expected effe | Seasonal ratio scaling for weekly CA influenza hospital admissions.\n\nMechanism:\n- For short-lag origins (last observation within 28 days of target_end_date):\n  Compute a seasonal intensity ratio by "}, {"node_id": "n015", "status": "PASS", "mae": 796.9620222780595, "summary": "The parent's ratio concept (scale prior-year target by current/prior intensity) is sound but its 3-week individual ratio is too noisy. Using a 12-week median for both numerator and denominator reduc | Aggregate seasonal ratio with 12-week window for weekly CA influenza hospital admissions.\n\nMechanism:\n- For short-lag origins (last observation within 28 days of target_end_date):\n  1. Find the prio"}, {"node_id": "n033", "status": "PASS", "mae": 647.6798982381944, "summary": "A supervised model can condition on the actual forecast lag, day-of-year, recent rolling levels, and prior-year same-week values, using both 14-day and 161-203-day training examples. Expected effect | Horizon-matched LightGBM lag-calendar model for weekly CA influenza hospital admissions.\n\nMechanism:\n- Determines the forecast lag (days between last observation and target_end_date).\n- Selects a ho"}]
```

# Selected parent result

```json
{"mae": 647.6798982381944, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Horizon-matched LightGBM lag-calendar model for weekly CA influenza hospital admissions.

Mechanism:
- Determines the forecast lag (days between last observation and target_end_date).
- Selects a horizon set H: H_short=[14] for lag<=28, H_long=[140,147,...,210] for lag>28.
- Builds training samples by iterating over historical target dates t and horizons h in H.
  For each (t, h), the cutoff is t-h (simulated issue date). Only rows <= cutoff are used.
  Features encode the available information at forecast time: lag_days, recent rolling
  statistics (last1, last2, median3, median8, median12), calendar features
  (day_of_year, week, year), and prior-year values (prior1, prior2).
- Fits a LightGBM (or GradientBoosting) regressor to predict admissions at t.
- For the actual forecast, computes the same features with cutoff=last_date and h=actual_lag.
- Fallback: median of last 3 observations if model fails or insufficient training data.

Applicability: Best when the relationship between recent levels, seasonal position, and
prior-year values is nonlinear and depends on the forecast horizon. The explicit lag_days
feature allows the model to learn different behavior for short vs long horizons. The
prior-year features capture seasonal recurrence, while rolling statistics capture recent
trend. This should improve calibration across both 28 short-lag and 7 long-lag origins
compared to a single ratio approach.

Deviation from planner: None significant. The implementation follows the planner direction
faithfully. The "add all H" fallback ensures sufficient training samples when the chosen
horizon bucket alone is insufficient.
"""

import json
import os
import numpy as np
import pandas as pd

try:
    from lightgbm import LGBMRegressor

    HAS_LGBM = True
except ImportError:
    from sklearn.ensemble import GradientBoostingRegressor

    HAS_LGBM = False


def find_nearest_in_df(df_subset, target_date, max_days=14):
    """Find the observation in df_subset closest to target_date within max_days.
    Returns the admissions value or None."""
    if df_subset.empty:
        return None
    date_diffs = (df_subset["date"] - target_date).abs()
    min_diff = date_diffs.min()
    if min_diff <= pd.Timedelta(days=max_days):
        idx = date_diffs.idxmin()
        return float(df_subset.loc[idx, "admissions"])
    return None


def build_features(df, target_date, h, cutoff):
    """Build feature vector for target_date with horizon h, using only rows <= cutoff."""
    available = df[df["date"] <= cutoff].reset_index(drop=True)

    if len(available) < 1:
        return None

    # Rolling statistics from available rows
    last1 = float(available["admissions"].iloc[-1])
    last2 = float(available["admissions"].iloc[-2]) if len(available) >= 2 else last1
    median3 = (
        float(available["admissions"].iloc[-3:].median())
        if len(available) >= 3
        else float(available["admissions"].median())
    )
    median8 = (
        float(available["admissions"].iloc[-8:].median())
        if len(available) >= 8
        else float(available["admissions"].median())
    )
    median12 = (
        float(available["admissions"].iloc[-12:].median())
        if len(available) >= 12
        else float(available["admissions"].median())
    )

    # Calendar features
    day_of_year = target_date.dayofyear
    week = target_date.isocalendar()[1]
    year = target_date.year

    # Prior year values (nearest within 14 days, among rows <= cutoff)
    prior1_target = target_date - pd.Timedelta(days=364)
    prior1 = find_nearest_in_df(available, prior1_target, max_days=14)
    if prior1 is None:
        prior1 = 0.0

    prior2_target = target_date - pd.Timedelta(days=728)
    prior2 = find_nearest_in_df(available, prior2_target, max_days=14)
    if prior2 is None:
        prior2 = 0.0

    return {
        "lag_days": float(h),
        "last1": last1,
        "last2": last2,
        "median3": median3,
        "median8": median8,
        "median12": median12,
        "day_of_year": float(day_of_year),
        "week": float(week),
        "year": float(year),
        "prior1": prior1,
        "prior2": prior2,
    }


def build_samples(df, H):
    """Build training samples for the given set of horizons H."""
    X_samples = []
    y_samples = []
    n = len(df)

    for idx in range(n):
        t = df["date"].iloc[idx]
        y = float(df["admissions"].iloc[idx])

        for h in H:
            cutoff = t - pd.Timedelta(days=h)
            n_available = int((df["date"] <= cutoff).sum())
            if n_available < 14:
                continue

            features = build_features(df, t, h, cutoff)
            if features is not None:
                X_samples.append(features)
                y_samples.append(y)

    return X_samples, y_samples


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
        lag_days = (target_end_date - last_date).days

        # Choose horizon set based on lag bucket
        H_short = [14]
        H_long = list(range(140, 211, 7))

        if lag_days <= 28:
            H = H_short
        else:
            H = H_long

        # Build training samples with chosen H
        X_samples, y_samples = build_samples(df, H)

        # If fewer than 30 samples, add all H values
        if len(X_samples) < 30:
            all_H = H_short + H_long
            X_samples, y_samples = build_samples(df, all_H)

        # If still < 10 samples, skip model and use fallback
        if len(X_samples) < 10:
            if n >= 3:
                prediction = float(df["admissions"].iloc[-3:].median())
            else:
                prediction = float(df["admissions"].iloc[-1])
        else:
            # Build feature matrix
            feature_names = [
                "lag_days",
                "last1",
                "last2",
                "median3",
                "median8",
                "median12",
                "day_of_year",
                "week",
                "year",
                "prior1",
                "prior2",
            ]
            X = pd.DataFrame(X_samples)[feature_names]
            y = np.array(y_samples)

            # Fit model
            if HAS_LGBM:
                model = LGBMRegressor(
                    n_estimators=200,
                    learning_rate=0.05,
                    max_depth=3,
                    num_leaves=7,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=0,
                    n_jobs=1,
                    deterministic=True,
                )
            else:
                model = GradientBoostingRegressor(
                    n_estimators=200, learning_rate=0.05, max_depth=3, random_state=0
                )

            model.fit(X, y)

            # Build prediction features for the actual target
            pred_features = build_features(df, target_end_date, lag_days, last_date)

            if pred_features is not None:
                X_pred = pd.DataFrame([pred_features])[feature_names]
                pred = float(model.predict(X_pred)[0])
                if np.isfinite(pred):
                    prediction = max(0.0, pred)
                else:
                    if n >= 3:
                        prediction = float(df["admissions"].iloc[-3:].median())
                    else:
                        prediction = float(df["admissions"].iloc[-1])
            else:
                # Fallback
                if n >= 3:
                    prediction = float(df["admissions"].iloc[-3:].median())
                else:
                    prediction = float(df["admissions"].iloc[-1])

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
