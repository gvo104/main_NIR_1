

```python
"""
Seasonal blend for short-lag when seasonal diverges from persistence.

Mechanism:
- If gap between last observation and target_end_date is <= 28 days:
  - Compute seasonal_anchor = target_end_date - 364 days.
  - Find closest observation within 28 days of seasonal_anchor.
  - If seasonal_val is found and |seasonal_val - last_val| / max(last_val, 1) > 0.4:
      forecast = 0.7 * last_val + 0.3 * seasonal_val
  - Otherwise: forecast = last_val (pure persistence)
  - If no seasonal match: forecast = last_val
- If gap is 29-91 days: blend 50/50 between persistence and seasonal (parent logic).
- If gap is > 91 days: use pure seasonal value (parent logic).

Rationale:
When the prior-year same-week value differs from the last observation by more than
40% in relative terms, the last value may be at a seasonal inflection point. Blending
70% persistence with 30% seasonal incorporates the expected level at the target week
and hedges against the risk that the last value is below (or above) the seasonal norm.

Fallbacks:
- Empty history after filtering -> prediction 0
- Missing issue_date in task.json -> use target_end_date as release cutoff
- No seasonal match found -> fall back to pure persistence
- Zero or non-finite last_val -> use seasonal value when available
- Non-finite forecast -> fall back to last_val or 0
- Clip to nonnegative
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = task.get("issue_date")
    if issue_date is not None:
        issue_date = pd.Timestamp(issue_date)
    else:
        issue_date = target_end_date

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter: only observations published by issue_date and before target
    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(drop=True)

    # Fallback: empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    # Get last observation
    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    # Compute seasonal anchor: target_end_date minus 364 days
    seasonal_anchor = target_end_date - pd.Timedelta(days=364)

    # Find closest observation within 28 days of seasonal_anchor
    date_diffs = (df["date"] - seasonal_anchor).abs()
    min_diff = date_diffs.min()

    seasonal_val = None
    if min_diff <= pd.Timedelta(days=28):
        mask = date_diffs <= pd.Timedelta(days=28)
        candidates = df[mask].copy()
        candidates["abs_diff"] = (candidates["date"] - seasonal_anchor).abs()
        candidates = candidates.sort_values(["abs_diff", "date"])
        seasonal_val = float(candidates["admissions"].iloc[0])

    # Compute gap in days
    gap_days = (target_end_date - last_date).days

    # Main logic based on gap
    if gap_days <= 28:
        # NEW: Seasonal blend when seasonal diverges from persistence
        if seasonal_val is not None and np.isfinite(last_val) and last_val > 0:
            rel_divergence = abs(seasonal_val - last_val) / max(last_val, 1.0)
            if rel_divergence > 0.4:
                forecast = 0.7 * last_val + 0.3 * seasonal_val
            else:
                forecast = last_val
        else:
            forecast = last_val
    elif gap_days <= 91:
        if seasonal_val is not None:
            forecast = 0.5 * last_val + 0.5 * seasonal_val
        else:
            forecast = last_val
    else:
        # Long gap: use pure seasonal value
        if seasonal_val is not None:
            forecast = seasonal_val
        else:
            forecast = last_val

    # Fallback: zero or missing last_val -> use seasonal when available
    if (not np.isfinite(last_val) or last_val == 0) and seasonal_val is not None:
        forecast = seasonal_val

    # Replace nonfinite values with last_val
    if not np.isfinite(forecast):
        forecast = last_val if np.isfinite(last_val) else 0.0

    # Clip to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```