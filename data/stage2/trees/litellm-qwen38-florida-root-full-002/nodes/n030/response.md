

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