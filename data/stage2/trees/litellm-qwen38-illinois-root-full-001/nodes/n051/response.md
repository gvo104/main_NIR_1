

```python
#!/usr/bin/env python3
"""
Multi-year seasonal average for long-lag forecasting of weekly Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short-lag branch):
  - Uses the parent's shrunk seasonal ratio adjustment (persistence adjusted by
    a trust-weighted ratio of prior-year values at the target and last-observed
    calendar positions). This is a superset of pure persistence.
- If lag_days > 28 (long-lag branch):
  - For k = 1, 2, 3: anchor_k = target_end_date - 364*k days.
  - For each anchor_k, find the observation in history closest to anchor_k
    within ±7 days (tie-break: earlier date wins).
  - Collect all found values into a list.
  - If the list is non-empty: forecast = mean of the list.
  - If the list is empty: expand window to ±14 days and retry.
  - If still empty: fall back to the overall median of all admissions.
- Clamp forecast to max(0.0, forecast).

Rationale: Averaging the same calendar-week value across all available prior
years reduces single-year noise in the annual analogue, improving the 7
long-lag origins (161–203 day gaps) where a single point estimate is most
vulnerable to seasonal variability.

Deviation from direction: The short-lag branch retains the parent's shrunk
seasonal ratio rather than pure persistence, since it is a strict improvement
over persistence (reduces to persistence when trust is low) and does not
conflict with the direction's long-lag contribution.
"""

import json
import os
import pandas as pd


def find_closest(df, anchor, window_days=7):
    """Find the observation closest to anchor within window_days.
    Returns (value, date) or (None, None) if no match.
    Tie-break: earlier date wins (df is sorted by date, so first match in idxmin).
    """
    date_diffs = (df["date"] - anchor).abs()
    mask = date_diffs <= pd.Timedelta(days=window_days)
    if not mask.any():
        return None, None
    candidates = df[mask]
    closest_idx = (candidates["date"] - anchor).abs().idxmin()
    return float(df.loc[closest_idx, "admissions"]), df.loc[closest_idx, "date"]


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: empty history
    if len(df) == 0:
        forecast = 0.0
    else:
        last_observed_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_observed_date).days

        if lag_days <= 28:
            # Short-lag branch: shrunk seasonal ratio adjustment (from parent)
            persistence = last_value

            anchor_target = target_end_date - pd.Timedelta(days=364)
            anchor_last = last_observed_date - pd.Timedelta(days=364)

            seasonal_target, target_date = find_closest(
                df, anchor_target, window_days=14
            )
            seasonal_last, last_date = find_closest(df, anchor_last, window_days=14)

            if seasonal_target is None or seasonal_last is None or seasonal_last == 0:
                forecast = persistence
            else:
                ratio = seasonal_target / seasonal_last
                dist_t = abs((target_date - anchor_target).days)
                dist_l = abs((last_date - anchor_last).days)
                proximity = max(0.01, 1.0 - min(dist_t, dist_l) / 14.0)
                trust = (seasonal_last / (seasonal_last + 50.0)) * proximity
                multiplier = 1.0 + trust * (ratio - 1.0)
                forecast = persistence * multiplier
        else:
            # Long-lag branch: multi-year seasonal average
            values_7 = []
            for k in range(1, 4):
                anchor_k = target_end_date - pd.Timedelta(days=364 * k)
                val, _ = find_closest(df, anchor_k, window_days=7)
                if val is not None:
                    values_7.append(val)

            if values_7:
                forecast = sum(values_7) / len(values_7)
            else:
                # Expand to ±14 days
                values_14 = []
                for k in range(1, 4):
                    anchor_k = target_end_date - pd.Timedelta(days=364 * k)
                    val, _ = find_closest(df, anchor_k, window_days=14)
                    if val is not None:
                        values_14.append(val)

                if values_14:
                    forecast = sum(values_14) / len(values_14)
                else:
                    # Last resort: overall median
                    forecast = float(df["admissions"].median())

    # Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```