

```python
"""
Short-lag trend-anchored seasonal blend for weekly Illinois influenza hospital admissions.

Mechanism: For short gaps (<=21 days between last observation and target end date),
blends a damped two-step trend from the last four weeks with the parent's 52-week
seasonal ratio. The seasonal component uses ratio = clip(last_val/last_prior, 0.25, 4.0)
applied to the target's prior-year value. The trend component extrapolates a linear
slope from the last 4 finite rows, damped by 0.7, projected over the gap in weeks.
The final prediction is 0.6*seasonal + 0.4*trend.

For large gaps (>21 days), the parent's multi-year seasonal baseline is preserved
unchanged: average of values at target_end_date - 364*k for k in [1,2,3].

Applicability: Most effective for the 28 short-lag origins where recent weekly
momentum (e.g., a visible ramp from 5 to 34 over four weeks) carries information
beyond the single last-value-to-prior-year ratio used by the parent.

Deviation: None from the planner direction. The implementation follows the specified
formula exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    task_path = "./input/task.json"
    with open(task_path, "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    history_path = "./input/history.csv"
    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only observations published by issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Handle edge case: empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Build date -> value mapping
    date_to_val = {}
    for _, row in df.iterrows():
        date_to_val[row["date"]] = float(row["admissions"])

    all_dates = df["date"].tolist()
    first_date = all_dates[0]
    last_date = all_dates[-1]
    last_val = date_to_val[last_date]

    # Helper: get value at a target date with nearest-within-3-days tolerance
    def get_value(target_date):
        """Get value at target_date, allowing nearest within 3 days."""
        if target_date in date_to_val:
            return date_to_val[target_date]
        best_val = None
        best_dist = 4  # must be <= 3
        for d in all_dates:
            dist = abs((d - target_date).days)
            if dist <= 3 and dist < best_dist:
                best_dist = dist
                best_val = date_to_val[d]
        return best_val

    # Compute gap in days
    gap = (target_end_date - last_date).days

    # Fallback function
    def fallback():
        if last_val is not None and np.isfinite(last_val):
            return max(0.0, float(last_val))
        return 0.0

    if gap <= 21:
        # --- Short-lag branch: seasonal ratio + damped trend blend ---

        # Seasonal component
        target_prior_date = target_end_date - pd.Timedelta(days=364)
        target_prior = get_value(target_prior_date)

        last_prior_date = last_date - pd.Timedelta(days=364)
        last_prior = get_value(last_prior_date)

        if (
            last_prior is not None
            and last_prior > 0
            and target_prior is not None
            and target_prior > 0
        ):
            ratio = last_val / last_prior
            ratio = float(np.clip(ratio, 0.25, 4.0))
            seasonal = target_prior * ratio
        else:
            seasonal = last_val

        # Trend component: damped linear extrapolation from last 4 finite rows
        # Get last up to 4 finite rows
        finite_rows = []
        for i in range(len(df) - 1, -1, -1):
            v = float(df.iloc[i]["admissions"])
            if np.isfinite(v):
                finite_rows.append((df.iloc[i]["date"], v))
            if len(finite_rows) >= 4:
                break
        finite_rows.reverse()  # chronological order

        trend = last_val
        if len(finite_rows) >= 3:
            start_date = finite_rows[0][0]
            val_at_start = finite_rows[0][1]
            end_date = finite_rows[-1][0]
            val_at_end = finite_rows[-1][1]
            date_span_days = (end_date - start_date).days
            if date_span_days > 0:
                slope = (val_at_end - val_at_start) / (date_span_days / 7.0)
                trend = val_at_end + 0.7 * slope * (gap / 7.0)
            else:
                slope = 0.0
                trend = val_at_end

        # Validate trend
        if len(finite_rows) < 3 or not np.isfinite(trend) or trend < 0:
            trend = last_val

        # Blend
        if np.isfinite(seasonal) and np.isfinite(trend):
            prediction = 0.6 * seasonal + 0.4 * trend
        else:
            prediction = seasonal

    else:
        # --- Large gap branch: multi-year seasonal baseline (unchanged from parent) ---
        collected_values = []
        for k in [1, 2, 3]:
            date_k = target_end_date - pd.Timedelta(days=364 * k)
            val_k = get_value(date_k)
            if val_k is not None:
                collected_values.append(val_k)

        if len(collected_values) >= 1:
            prediction = float(np.mean(collected_values))
        else:
            prediction = last_val

    # Clamp to finite nonnegative
    if not np.isfinite(prediction):
        prediction = fallback()
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```