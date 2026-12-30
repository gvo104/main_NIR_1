

```python
"""
Calendar seasonal anchor with same-season adjustment gate for weekly Florida influenza hospital admissions.

Mechanism:
1. Read ./input/task.json for issue_date and target_end_date. Read ./input/history.csv, parse dates,
   keep rows with date <= issue_date, and sort ascending. If empty, write 0.0.
2. Set anchor_date = target_end_date - 364 days. Choose A as the row closest to anchor_date within
   21 days (earliest on a tie). If none, try anchor_date - 364 days (two years prior) within 21 days.
   If still none, set A = median of all admissions and has_anchor = False.
3. Compute lag_days = max(0, (target_end_date - last_date).days).
4. If has_anchor and lag_days <= 70: compute same-season adjustment.
   - current_recent = median of last up to 8 rows
   - prior_recent = median of rows within 7 days of the anchor row's date
   - If prior_recent > 0 and finite: adj = cap(1 + 0.5*(current_recent/prior_recent - 1), 0.6, 1.6)
   - Otherwise: adj = 1.0
5. If lag_days <= 28: prediction = 0.5 * last_value + 0.5 * A * adj (renormalized over finite terms).
   If no finite term exists, prediction = 0.0.
   Otherwise: prediction = A * adj if A is finite, else last_value if finite, else median, else 0.0.
6. Replace nonfinite or negative values with 0.0. Write {"prediction": float} to ./working/prediction.json.

Applicability: This approach uses the prior-year value at the target calendar week as the primary anchor,
which is appropriate when the latest observation is far from the target (long-lag origins). For short-lag
origins where recent same-season data exist, a damped same-season ratio refines the anchor. This avoids
the parent's flaw of scaling by a spring-to-winter ratio that uses an inappropriate denominator when the
seasonal position changes dramatically.

No material deviation from the assigned direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Step 1: Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df[df["date"] <= issue_date].sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Step 2: Find anchor A
    anchor_date = target_end_date - pd.Timedelta(days=364)

    A = None
    has_anchor = False
    anchor_row_date = None

    # Try anchor_date within 21 days
    diffs = (df["date"] - anchor_date).abs()
    min_diff = diffs.min()

    if min_diff <= pd.Timedelta(days=21):
        # Find all rows with this minimum distance, pick earliest date
        candidates = df[diffs == min_diff].sort_values("date")
        A = float(candidates.iloc[0]["admissions"])
        has_anchor = True
        anchor_row_date = candidates.iloc[0]["date"]
    else:
        # Try anchor_date - 364 days (two years prior) within 21 days
        anchor_date_2 = anchor_date - pd.Timedelta(days=364)
        diffs2 = (df["date"] - anchor_date_2).abs()
        min_diff2 = diffs2.min()

        if min_diff2 <= pd.Timedelta(days=21):
            candidates = df[diffs2 == min_diff2].sort_values("date")
            A = float(candidates.iloc[0]["admissions"])
            has_anchor = True
            anchor_row_date = candidates.iloc[0]["date"]
        else:
            A = float(df["admissions"].median())
            has_anchor = False

    # Step 3: Compute lag_days
    last_date = df["date"].iloc[-1]
    lag_days = max(0, (target_end_date - last_date).days)

    # Step 4: Same-season adjustment
    adj = 1.0
    if has_anchor and lag_days <= 70:
        # current_recent = median of last up to 8 rows
        last_8 = df["admissions"].iloc[-8:]
        current_recent = float(last_8.median())

        # prior_recent = median of rows within 7 days of the anchor row's date
        prior_mask = (df["date"] - anchor_row_date).abs() <= pd.Timedelta(days=7)
        prior_rows = df.loc[prior_mask, "admissions"]

        if len(prior_rows) > 0:
            prior_recent = float(prior_rows.median())
            if np.isfinite(prior_recent) and prior_recent > 0:
                adj = 1.0 + 0.5 * (current_recent / prior_recent - 1.0)
                adj = max(0.6, min(1.6, adj))
            # else keep adj = 1.0
        # else keep adj = 1.0

    # Step 5: Compute prediction
    last_value = float(df["admissions"].iloc[-1])
    a_adj = A * adj

    if lag_days <= 28:
        # Renormalized blend of finite terms
        if np.isfinite(last_value) and np.isfinite(a_adj):
            prediction = 0.5 * last_value + 0.5 * a_adj
        elif np.isfinite(last_value):
            prediction = last_value
        elif np.isfinite(a_adj):
            prediction = a_adj
        else:
            prediction = 0.0
    else:
        if np.isfinite(A):
            prediction = A * adj
        elif np.isfinite(last_value):
            prediction = last_value
        else:
            prediction = float(df["admissions"].median())
            if not np.isfinite(prediction) or prediction < 0:
                prediction = 0.0

    # Step 6: Sanitize
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```