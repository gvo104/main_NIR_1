

```python
"""
Log-linear trend for short-lag origins with local prior-year OLS for long-lag origins.

Mechanism:
- Compute lag = (target_end_date - last_observed_date).days.
- If lag <= 28 (short-lag origin):
    a. Select last min(6, len(df)) rows. Filter to rows where admissions > 0.
    b. If fewer than 3 non-zero rows: fall back to linear OLS trend on last min(6,len) rows.
    c. Otherwise: compute day_offsets = (date - first_selected_date).days as x,
       log(admissions) as y. Fit OLS y = slope*x + intercept.
    d. Extrapolate to target_x = (target_end_date - first_selected_date).days.
    e. prediction = exp(intercept + slope * target_x).
    f. Fallback: if prediction non-finite or < 0, or R-squared < 0, use linear OLS trend.
    g. Clip final prediction at 0.
- If lag > 28 (long-lag origin): use local OLS trend around the annual analogue date
  (target_end_date - 364 days), same as parent.

Rationale: During seasonal onset (Oct-Jan), flu admissions follow approximately
exponential growth. A log-linear model captures this curvature better than a
linear fit, producing higher forecasts during accelerating growth and reducing
underprediction bias. The R-squared guard ensures we only use the log-linear
model when it actually fits the data well.
"""

import json
import os
import numpy as np
import pandas as pd


def linear_ols_prediction(df, target_end_date, n=6):
    """Fit OLS linear regression on last n rows and extrapolate to target date."""
    n = min(n, len(df))
    if n < 2:
        return float(df.iloc[-1]["admissions"])
    recent = df.tail(n).reset_index(drop=True)
    first_date = recent.iloc[0]["date"]
    x = (recent["date"] - first_date).dt.days.values.astype(float)
    y = recent["admissions"].values.astype(float)
    if np.var(x) == 0:
        return float(y[-1])
    slope, intercept = np.polyfit(x, y, 1)
    target_x = float((target_end_date - first_date).days)
    pred = intercept + slope * target_x
    return max(0.0, float(pred))


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Handle empty history
    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    last_observed_date = df.iloc[-1]["date"]
    lag = (target_end_date - last_observed_date).days

    if lag <= 28:
        # Short-lag: log-linear trend extrapolation
        n = min(6, len(df))
        recent = df.tail(n).reset_index(drop=True)

        # Filter to positive admissions for log transform
        positive = recent[recent["admissions"] > 0].reset_index(drop=True)

        if len(positive) < 3:
            # Fallback: linear OLS on all recent rows
            prediction = linear_ols_prediction(df, target_end_date, n)
        else:
            first_date = positive.iloc[0]["date"]
            x = (positive["date"] - first_date).dt.days.values.astype(float)
            y = np.log(positive["admissions"].values.astype(float))

            if np.var(x) == 0:
                prediction = float(positive["admissions"].iloc[-1])
            else:
                slope, intercept = np.polyfit(x, y, 1)
                target_x = float((target_end_date - first_date).days)
                log_pred = intercept + slope * target_x
                prediction = float(np.exp(log_pred))

                # Check R-squared: if < 0, model is worse than mean
                y_pred = intercept + slope * x
                ss_res = np.sum((y - y_pred) ** 2)
                ss_tot = np.sum((y - np.mean(y)) ** 2)
                r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

                if (not np.isfinite(prediction)) or prediction < 0 or r_squared < 0:
                    # Fallback to linear OLS
                    prediction = linear_ols_prediction(df, target_end_date, n)

        prediction = max(0.0, float(prediction))

    else:
        # Long-lag: local prior-year linear season (same as parent)
        analogue_date = target_end_date - pd.Timedelta(days=364)

        date_diffs = (df["date"] - analogue_date).abs()
        mask_21 = date_diffs <= pd.Timedelta(days=21)
        candidates_21 = df[mask_21]

        if len(candidates_21) >= 2:
            day_offsets = (candidates_21["date"] - analogue_date).dt.days.values.astype(
                float
            )
            if np.var(day_offsets) > 0:
                y = candidates_21["admissions"].values.astype(float)
                slope, intercept = np.polyfit(day_offsets, y, 1)
                prediction = intercept

                if not np.isfinite(prediction) or prediction < 0:
                    prediction = float(candidates_21["admissions"].median())
            else:
                prediction = float(candidates_21["admissions"].median())
        elif len(candidates_21) == 1:
            prediction = float(candidates_21["admissions"].iloc[0])
        else:
            # Widen to ±35 days
            mask_35 = date_diffs <= pd.Timedelta(days=35)
            candidates_35 = df[mask_35]

            if len(candidates_35) >= 1:
                prediction = float(candidates_35["admissions"].median())
            else:
                # Same month ±1 month in previous year
                target_month = target_end_date.month
                prev_year = target_end_date.year - 1
                months_in_range = set()
                for offset in [-1, 0, 1]:
                    m = (target_month + offset - 1) % 12 + 1
                    months_in_range.add(m)

                mask3 = (df["date"].dt.month.isin(months_in_range)) & (
                    df["date"].dt.year == prev_year
                )
                candidates3 = df[mask3]

                if len(candidates3) > 0:
                    prediction = float(candidates3["admissions"].median())
                else:
                    # Median of last 52 rows
                    last52 = df.tail(52)
                    prediction = float(last52["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = float(df.iloc[-1]["admissions"])

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```