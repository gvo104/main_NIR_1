

```python
"""
Multi-week seasonal ratio for short-lag origins in weekly Florida influenza
hospital admissions forecasting.

Mechanism:
1. Read task.json for target_end_date; read history.csv, sort by date.
2. If history is empty, write 0.0 and exit.
3. Compute last_obs_date, last_obs, and gap_days = (target_end_date - last_obs_date).days.
4. Short lag (gap_days <= 28):
   - at = find_analogue(target_end_date)  (last year's value at target week)
   - For each of the last min(3, len(df)) observations at date d_i with value v_i:
     - al_i = find_analogue(d_i)
     - If at is not None, al_i is not None, and al_i > 0:
       record ratio_pred_i = v_i * (at / al_i)
   - If at least one valid ratio_pred exists: forecast = mean of valid ratio_preds
   - If none valid: forecast = last_obs (persistence fallback)
5. Long lag (gap_days > 28):
   - analogue_date = target_end_date - 364 days
   - Find all history rows with dates within +/-21 days of analogue_date
   - If found: proximity weights w_i = 1/(1 + |date_i - analogue_date|.days / 7.0)
     forecast = sum(w_i * obs_i) / sum(w_i)
   - If not found: forecast = last_obs
6. Clamp to max(0, forecast).
7. Write prediction.json.

Rationale: Averaging ratio-adjusted predictions from the last 3 weeks reduces
single-observation noise in the seasonal ratio, lowering MAE on the 28 short-lag
origins where the last observation is volatile. The parent used only the last
observation in the ratio, making the forecast sensitive to one week's outlier.

Deviation from parent: The short-lag branch now uses the last 3 observations
instead of just the last 1, computing a ratio-adjusted prediction for each and
averaging them. The long-lag branch is unchanged from the parent.

Deterministic, no training. Well under 120 seconds.
"""

import json
import os
import pandas as pd


def find_analogue(df, date):
    """
    Find the analogue value for a given date.
    Computes lookup = date - 364 days (52 weeks, preserves day-of-week).
    Searches for exact date match; if not found, searches within +/-14 days
    for the nearest available date.
    Returns the admissions value as float, or None if no match found.
    """
    lookup = date - pd.Timedelta(days=364)

    # Primary: exact date match
    exact = df[df["date"] == lookup]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # Fallback: search +/-14 days for nearest available date
    lower = lookup - pd.Timedelta(days=14)
    upper = lookup + pd.Timedelta(days=14)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    candidates = df[mask].copy()

    if len(candidates) > 0:
        candidates["distance"] = (candidates["date"] - lookup).abs()
        candidates = candidates.sort_values("distance")
        return float(candidates.iloc[0]["admissions"])

    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: if history is empty, write 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Compute gap between last observation and target
    last_obs_date = df.iloc[-1]["date"]
    last_obs = float(df.iloc[-1]["admissions"])
    gap_days = (target_end_date - last_obs_date).days

    if gap_days <= 28:
        # Short lag: multi-week seasonal ratio adjustment
        at = find_analogue(df, target_end_date)

        ratio_preds = []
        n_weeks = min(3, len(df))
        for i in range(n_weeks):
            idx = len(df) - 1 - i  # index counting from the end
            d_i = df.iloc[idx]["date"]
            v_i = float(df.iloc[idx]["admissions"])

            al_i = find_analogue(df, d_i)
            if at is not None and al_i is not None and al_i > 0:
                ratio_preds.append(v_i * (at / al_i))

        if len(ratio_preds) > 0:
            forecast = sum(ratio_preds) / len(ratio_preds)
        else:
            # Fallback to persistence if no valid ratio predictions
            forecast = last_obs
    else:
        # Long lag: proximity-weighted average around the annual analogue date
        analogue_date = target_end_date - pd.Timedelta(days=364)

        lower = analogue_date - pd.Timedelta(days=21)
        upper = analogue_date + pd.Timedelta(days=21)
        mask = (df["date"] >= lower) & (df["date"] <= upper)
        neighbourhood = df[mask].copy()

        if len(neighbourhood) > 0:
            neighbourhood["dist_days"] = (
                neighbourhood["date"] - analogue_date
            ).abs().dt.total_seconds() / 86400.0

            neighbourhood["weight"] = 1.0 / (1.0 + neighbourhood["dist_days"] / 7.0)

            weighted_sum = (neighbourhood["weight"] * neighbourhood["admissions"]).sum()
            weight_total = neighbourhood["weight"].sum()
            forecast = float(weighted_sum / weight_total)
        else:
            forecast = last_obs

    # Ensure nonnegative
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```