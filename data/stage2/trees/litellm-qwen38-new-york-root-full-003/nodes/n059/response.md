

```python
"""
Multi-year seasonal reference with ratio scaling for short-lag forecasting of NY influenza hospital admissions.

Mechanism:
- For short-lag origins (lag_days <= 28):
  1. Compute ref_target = target_end_date - 364 days.
  2. For n = 0, 1, 2, ...: compute candidate_date = ref_target - n*364 days. Find the row in history closest to candidate_date within ±14 days tolerance. Collect all found values. Stop when candidate_date is more than 14 days before the first date in history.
  3. If >= 1 value found: seasonal_ref = mean of all found values. If 0 found: fallback to persistence (forecast = last_value).
  4. Compute last_year_recent: find row closest to last_observed_date - 364 days within ±14 days.
  5. If last_year_recent found and > 0: ratio = last_value / last_year_recent. If 0.1 <= ratio <= 3.0: forecast = seasonal_ref * ratio. Else: forecast = last_value.
  6. If last_year_recent not found or = 0: forecast = seasonal_ref (use shape without intensity adjustment).
- For long-lag origins (lag_days > 28): single-year seasonal reference with median fallback (same as parent).

Applicability: Averaging the same-calendar-week value across all available years in history reduces year-to-year variance in the seasonal shape estimate. The ratio scaling still adjusts for current-year intensity, so a more stable shape reference improves accuracy without losing the intensity adaptation.

Deviation from parent: The parent uses only k=1 (last year) as the seasonal reference. This implementation averages across all available years at the same calendar week for a lower-variance shape estimate, while the ratio scaling handles intensity separately. When only one year's value is available, the multi-year mean reduces to the single-year value (identical to parent behavior).
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(df, target_date, tolerance_days=14):
    """Find the row in df closest to target_date within tolerance_days. Returns the admissions value or None."""
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=tolerance_days)
    if mask.any():
        idx = date_diffs[mask].idxmin()
        return float(df.loc[idx, "admissions"])
    return None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_observed_date = df["date"].iloc[-1]
    last_value = float(df["admissions"].iloc[-1])
    first_date = df["date"].iloc[0]

    # Compute lag in days
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 28:
        # Short lag: multi-year seasonal reference with ratio scaling
        # Step 1: Compute ref_target
        ref_target = target_end_date - pd.Timedelta(days=364)

        # Step 2: Collect multi-year values
        seasonal_values = []
        n = 0
        while True:
            candidate_date = ref_target - pd.Timedelta(days=n * 364)
            if candidate_date < first_date - pd.Timedelta(days=14):
                break
            val = find_closest(df, candidate_date, tolerance_days=14)
            if val is not None:
                seasonal_values.append(val)
            n += 1

        # Step 3: Compute seasonal_ref
        if len(seasonal_values) >= 1:
            seasonal_ref = float(np.mean(seasonal_values))
        else:
            # No multi-year values found: persistence fallback
            forecast = last_value
            forecast = max(0.0, forecast)
            if not np.isfinite(forecast):
                forecast = 0.0
            os.makedirs("./working", exist_ok=True)
            with open("./working/prediction.json", "w") as f:
                json.dump({"prediction": forecast}, f)
            return

        # Step 4: Find last_year_recent
        ref_recent = last_observed_date - pd.Timedelta(days=364)
        last_year_recent = find_closest(df, ref_recent, tolerance_days=14)

        # Step 5 & 6: Apply ratio scaling or fallback
        if last_year_recent is not None and last_year_recent > 0:
            ratio = last_value / last_year_recent
            if 0.1 <= ratio <= 3.0:
                forecast = seasonal_ref * ratio
            else:
                forecast = last_value  # persistence fallback
        else:
            forecast = seasonal_ref  # use shape without intensity adjustment

    else:
        # Long lag: single-year seasonal reference (k=1)
        ref = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - ref).abs()
        mask = date_diffs <= pd.Timedelta(days=14)

        if mask.any():
            idx = date_diffs[mask].idxmin()
            forecast = float(df.loc[idx, "admissions"])
        else:
            # Fallback: overall median
            forecast = float(df["admissions"].median())

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```