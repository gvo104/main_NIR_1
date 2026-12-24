

```python
"""
Seasonal ratio scaling for long-lag origins with damped bidirectional OLS trend
for short-lag origins, for weekly California influenza hospital admissions.

Mechanism:
- If gap <= 14 (short-lag): Damped bidirectional OLS trend (same as parent).
  Take last min(6, len) rows, fit OLS, if R^2 >= 0.2 extrapolate with 0.8 damping,
  else use persistence.
- If gap > 14 (long-lag):
  1. Compute 52-week seasonal analogue: closest date in history to target_end_date - 364 days
     (tolerance 14 days), with fallbacks to ISO-week median, seasonal median, overall median.
  2. Compute seasonal ratio:
     a. Take last min(6, len(history)) rows.
     b. For each row, shift its date back by 364 days.
     c. Find all history rows within ±7 days of each shifted date.
     d. ratio = median(last_6_admissions) / median(all_matched_last_year_admissions).
     e. If no matches or median is 0, ratio = 1.0.
     f. Cap ratio at [0.7, 1.5].
  3. forecast = analogue * ratio.
- Clamp to >= 0, ensure finite.

Rationale: When the current season's recent level differs substantially from the
same period last year, the raw 52-week analogue is biased. The capped seasonal
ratio corrects for inter-seasonal intensity variation, improving forecasts on
long-lag origins (161-203 day gaps) where the last observations are from a
different season than the target.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    history = pd.read_csv("./input/history.csv")
    history["date"] = pd.to_datetime(history["date"])
    history = history.sort_values("date").reset_index(drop=True)

    # Keep only rows on or before issue_date (safety filter)
    history = history[history["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    # If history is empty, write zero and exit
    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    # If history has < 3 rows, use overall median as fallback
    if len(history) < 3:
        forecast = float(history["admissions"].median())
        forecast = max(0.0, forecast) if np.isfinite(forecast) else 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Compute gap between latest observation and target
    latest_date = history["date"].iloc[-1]
    gap = (target_end_date - latest_date.to_pydatetime()).days

    if gap <= 14:
        # Damped bidirectional trend branch (same as parent)
        n_recent = min(6, len(history))
        recent = history.tail(n_recent).reset_index(drop=True)

        if n_recent < 3:
            # Persistence fallback: not enough data for a meaningful trend
            forecast = float(recent["admissions"].iloc[-1])
        else:
            y = recent["admissions"].values.astype(float)
            x = np.arange(n_recent, dtype=float)

            # OLS linear regression via numpy polyfit
            slope, intercept = np.polyfit(x, y, 1)

            # Compute R²
            y_hat = intercept + slope * x
            ss_res = np.sum((y - y_hat) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)

            if ss_tot > 0:
                r_squared = 1.0 - ss_res / ss_tot
            else:
                r_squared = 0.0

            if r_squared >= 0.2:
                # Damped trend extrapolation (works for both positive and negative slopes)
                weeks_ahead = gap // 7
                target_x = n_recent + weeks_ahead - 1
                forecast = intercept + 0.8 * slope * target_x
            else:
                # Persistence fallback: trend not significant
                forecast = float(y[-1])
    else:
        # Seasonal analogue branch with seasonal ratio scaling
        analogue_date = target_end_date - timedelta(days=364)
        analogue_ts = pd.Timestamp(analogue_date)

        # Find the row closest to the analogue date
        history["dist_days"] = (history["date"] - analogue_ts).abs().dt.days

        min_dist_idx = history["dist_days"].idxmin()
        min_dist = int(history.loc[min_dist_idx, "dist_days"])

        if min_dist <= 14:
            # Primary mechanism: direct 52-week analogue (tolerance up to 14 days)
            analogue_value = float(history.loc[min_dist_idx, "admissions"])
        else:
            # Fallback 1: ISO week match in the analogue's ISO year
            iso_year, iso_week, _ = analogue_date.isocalendar()
            iso_cal = history["date"].dt.isocalendar()
            mask = (iso_cal["year"] == iso_year) & (iso_cal["week"] == iso_week)
            candidates = history.loc[mask, "admissions"]

            if len(candidates) > 0:
                analogue_value = float(candidates.median())
            else:
                # Fallback 2: median of Nov 1 – Jan 31 in the analogue's calendar year
                year = analogue_date.year
                nov_start = pd.Timestamp(year=year, month=11, day=1)
                jan_end = pd.Timestamp(year=year + 1, month=1, day=31)
                mask2 = (history["date"] >= nov_start) & (history["date"] <= jan_end)
                candidates2 = history.loc[mask2, "admissions"]

                if len(candidates2) > 0:
                    analogue_value = float(candidates2.median())
                else:
                    # Fallback 3: overall median
                    analogue_value = float(history["admissions"].median())

        # Compute seasonal ratio
        n_ratio = min(6, len(history))
        recent_for_ratio = history.tail(n_ratio).reset_index(drop=True)
        recent_admissions = recent_for_ratio["admissions"].values.astype(float)
        recent_median = float(np.median(recent_admissions))

        # For each recent row, shift date back by 364 days and find matches within ±7 days
        matched_last_year = []
        for _, row in recent_for_ratio.iterrows():
            shifted_date = row["date"] - pd.Timedelta(days=364)
            lower = shifted_date - pd.Timedelta(days=7)
            upper = shifted_date + pd.Timedelta(days=7)
            mask_match = (history["date"] >= lower) & (history["date"] <= upper)
            matched_vals = history.loc[mask_match, "admissions"].values
            if len(matched_vals) > 0:
                matched_last_year.extend(matched_vals.tolist())

        if len(matched_last_year) > 0:
            last_year_median = float(np.median(matched_last_year))
            if last_year_median > 0:
                ratio = recent_median / last_year_median
                # Cap ratio at [0.7, 1.5]
                ratio = max(0.7, min(1.5, ratio))
            else:
                ratio = 1.0
        else:
            ratio = 1.0

        forecast = analogue_value * ratio

    # Ensure nonnegative and finite
    if not np.isfinite(forecast):
        forecast = 0.0
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```