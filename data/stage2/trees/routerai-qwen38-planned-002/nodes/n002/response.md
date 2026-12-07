

```python
"""Weighted multi-year seasonal average by ISO week for influenza hospitalization forecasting.
Matches all historical observations in the same ISO week as target_end_date, applies
exponential recency decay (rate 0.5), and returns the weighted mean. Falls back to
nearest 52-week observation if no same-week matches exist. This captures the seasonal
pattern while smoothing year-to-year noise, improving over the persistence baseline."""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    target_iso_year, target_iso_week, _ = target_end.isocalendar()

    # Compute ISO year and week for each history row
    iso = history["date"].dt.isocalendar()
    hist_iso_year = iso["year"].astype(int)
    hist_iso_week = iso["week"].astype(int)

    # Filter to observations in the same ISO week number
    mask = hist_iso_week == target_iso_week
    same_week = history[mask].copy()
    same_week["iso_year"] = hist_iso_year[mask].values

    if len(same_week) == 0:
        # Fallback: nearest observation to 52 weeks before target_end_date
        target_52 = target_end - pd.Timedelta(weeks=52)
        diffs = (history["date"] - target_52).abs()
        idx = diffs.idxmin()
        return max(0.0, float(history.loc[idx, "admissions"]))

    # Exponential recency weighting
    years_ago = target_iso_year - same_week["iso_year"]
    weights = np.exp(-0.5 * years_ago.values)

    # Weighted average, clamped to nonnegative
    prediction = np.average(same_week["admissions"].values, weights=weights)
    return max(0.0, float(prediction))


def main():
    history = pd.read_csv("input/history.csv", parse_dates=["date"])
    task = json.loads(Path("input/task.json").read_text())
    prediction = float(forecast(history, task))

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": prediction}, allow_nan=False)
    )


if __name__ == "__main__":
    main()
```