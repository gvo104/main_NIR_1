"""
Short-lag seasonal-ratio persistence for weekly California influenza
hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observed_date).days
- If target_lag_days <= 28 (short lag):
  - Define anchor_value(anchor_date): if a history date exactly equals
    anchor_date, return that admissions value; otherwise, if rows exist
    within 14 calendar days of anchor_date, return their mean; otherwise
    return None.
  - target_anchor = target_end_date - 364 days
  - last_anchor = last_date - 364 days
  - If target_value is finite and last_value is finite and last_value > 0:
    prediction = last_y * target_value / last_value
  - If last_value is missing or zero:
    prediction = 0.5 * (last_y + target_value) when target_value is finite,
    else last_y
  - If any value is nonfinite: prediction = last_y
  - Clip to zero.
- If target_lag_days > 28 (long lag):
  - If n >= 104: Fit harmonic regression
    y = b0 + b1*t + b2*sin(2*pi*t/52) + b3*cos(2*pi*t/52)
    Prediction at target date.
  - If n < 104 or lstsq fails: Fall back to multi-year seasonal average
    (anchor at target_end_date - 364*k, collect within ±14 days, mean).
- Clip to nonnegative, ensure finite.

Rationale: At 14-day lead times, the ratio of the prior-year target week to
the prior-year week aligned with the last observation carries seasonal growth
that pure persistence discards. Applying that ratio to the last observed
admissions should lower MAE on the 28 short-lag origins when both prior-year
dates are available, especially in November.

Control check (sample n082):
  last_date=2024-11-09, last_y=142, target_end_date=2024-11-23
  target_lag_days=14 <= 28 -> short-lag branch
  target_anchor=2023-11-25 -> 459 (exact match)
  last_anchor=2023-11-11  -> 231 (exact match)
  prediction = 142 * 459 / 231 ≈ 282.16
"""

import json
import os
import numpy as np
import pandas as pd


def _anchor_value(dates, y, anchor_date):
    """Return the admissions value at anchor_date.

    If a history date exactly equals anchor_date, return that value.
    Otherwise, if rows exist within 14 calendar days of anchor_date,
    return their mean. Otherwise return None.
    """
    exact_mask = dates == anchor_date
    if exact_mask.any():
        return float(y[exact_mask][0])

    date_diffs = np.abs((dates - anchor_date).days).values
    mask = date_diffs <= 14
    if mask.any():
        return float(np.mean(y[mask]))

    return None


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    last_observed_date = dates[-1]
    target_lag_days = (target_end_date - last_observed_date).days

    if target_lag_days <= 28:
        # Short lag: seasonal-ratio persistence
        last_y = float(y[-1])

        target_anchor = target_end_date - pd.Timedelta(days=364)
        last_anchor = last_observed_date - pd.Timedelta(days=364)

        target_value = _anchor_value(dates, y, target_anchor)
        last_value = _anchor_value(dates, y, last_anchor)

        # Main mechanism: seasonal ratio
        if (
            target_value is not None
            and np.isfinite(target_value)
            and last_value is not None
            and np.isfinite(last_value)
            and last_value > 0
        ):
            prediction = last_y * target_value / last_value
        else:
            # Fallback: last_value missing or zero
            if target_value is not None and np.isfinite(target_value):
                prediction = 0.5 * (last_y + target_value)
            else:
                prediction = last_y

        # Clip to zero
        prediction = max(0.0, prediction)

    else:
        # Long lag: harmonic regression with seasonal average fallback
        prediction = None

        if n >= 104:
            try:
                first_date = dates[0]
                t = (dates - first_date).days / 7.0
                target_t = (target_end_date - first_date).days / 7.0

                sin_term = np.sin(2.0 * np.pi * t / 52.0)
                cos_term = np.cos(2.0 * np.pi * t / 52.0)

                A = np.column_stack([np.ones(n), t, sin_term, cos_term])
                coeffs, residuals, rank, sv = np.linalg.lstsq(A, y, rcond=None)

                if rank < 4:
                    raise ValueError(f"Design matrix rank deficient: {rank}")

                target_sin = np.sin(2.0 * np.pi * target_t / 52.0)
                target_cos = np.cos(2.0 * np.pi * target_t / 52.0)

                prediction = float(
                    coeffs[0]
                    + coeffs[1] * target_t
                    + coeffs[2] * target_sin
                    + coeffs[3] * target_cos
                )

                if not np.isfinite(prediction):
                    prediction = None
            except Exception:
                prediction = None

        # Fallback: multi-year seasonal average
        if prediction is None:
            collected_values = []
            first_date = dates[0]

            for k in range(1, 10):
                anchor_date = target_end_date - pd.Timedelta(days=364 * k)

                if anchor_date + pd.Timedelta(days=14) < first_date:
                    break

                date_diffs = np.abs((dates - anchor_date).days).values
                mask = date_diffs <= 14
                if mask.any():
                    collected_values.extend(y[mask].tolist())

            if collected_values:
                prediction = float(np.mean(collected_values))
            else:
                prediction = float(np.mean(y))

        # Clip to nonnegative
        prediction = max(0.0, prediction)

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = float(np.mean(y))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
