# Planning contract

Select K independently implementable directions for the supplied parent. Base the selection on the released data, the parent's code and aggregate score, and the ancestor path. A score difference is evidence about overall performance, not about why or on which dates a method failed.

For a successful parent, compare plausible predictive signals and assumptions before selecting the directions. Ask what information the parent discards and which methods could use it at the measured lead times. Prefer alternatives whose core forecast mechanisms differ when supported by the inputs. A change to a window, weight, or switch between the same estimates is a refinement. Retain refinements with a concrete expected benefit. For a failed parent, propose repairs to the failing operation that preserve its interface and intended method.

Use only rows released by the issue date. Resolve dates and horizons on the calendar. For a learned method, state how historical training features match the information and horizon available at forecast time. Provide a fallback for missing prerequisites, including zero denominators whenever relevant.

Each direction must use one supplied fixed input as its check. Use its case ID and list one to three distinct observation dates shown in its recent or calendar rows. These dates must be available to the forecast on that input. State the expected branch or a verifiable result on that case. Use the actual dates and values in the supplied cases. Prefer a branch or invariant when exact forecast arithmetic is cumbersome. Do not invent a separate dated example.

Return only one JSON object with the top-level key "directions" containing exactly K elements. Each element must have exactly the following fields:

```json
{
  "title": "<short name>",
  "hypothesis": "<signal, expected effect and when>",
  "rationale": "<one observation from the supplied context>",
  "implementation_instructions": "<steps, required inputs and fallback>",
  "check": {
    "case_id": "<short_lag or long_lag>",
    "observation_dates": ["<YYYY-MM-DD from that case>"],
    "expected": "<one short statement of branch or expected result>"
  }
}
```

Keep the directions concise. Each text field has a 3000-character limit, except titles (120) and the check expectation (400). Output the final object directly, without a Markdown fence.

K = 2

# Task

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released inputs

history.csv columns: date (Saturday), admissions (nonnegative integer)
Representative released history at the first validation origin:
- issue_date: 2024-09-25
- reference_date: 2024-09-28
- target_end_date: 2024-10-05
- rows: 83
- date range: 2022-10-01 through 2024-04-27

Representative history.csv rows:
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 275.22857142857146, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 275.22857142857146, "summary": "Level persistence: the most recent observation is the best single-point estimate of the current level. Primary signal is the last observed value itself. Most reliable in short_lag where the last obs | Naive Last Observation forecast for weekly Illinois influenza hospital admissions.\n\nMechanism: The forecast is the admissions value of the last row in history.csv,\nclamped to be nonnegative. This se"}, {"node_id": "n009", "status": "PASS", "mae": 466.03619077672414, "summary": "A learned gap-aware linear model can combine previous-year target, last available value, last previous-year value, and availability gap. It should lower MAE by using multi-year seasonal lag relation | Gap-aware seasonal Ridge model for weekly Illinois influenza hospital admissions.\n\nMechanism: A Ridge regression model is trained on simulated forecast origins across\nthe history. For each potential"}, {"node_id": "n020", "status": "PASS", "mae": 1187735.326969138, "summary": "The parent's pooled Ridge combines all 14-day and 161-203-day origins in one raw linear model, which is consistent with its worse aggregate MAE (466 vs 275). Stratifying by lag, standardising, model | Lag-stratified log1p seasonal Ridge with long-gap prior fallback.\n\nMechanism: Instead of pooling all lag values in one model (as the parent does),\nthis implementation stratifies training examples by"}, {"node_id": "n042", "status": "PASS", "mae": 433.0751990049636, "summary": "The parent's huge MAE can be reduced by keeping its lag-stratified seasonal features but preventing unbounded expm1 extrapolation and gating the learned output with a recent same-lag backtest. When  | Bounded backtested lag-stratified seasonal Ridge.\n\nMechanism: For each lag L in [14, 161, 168, 175, 182, 189, 196, 203],\nbuild training rows where d-L and d-364 are available (nearest within 3 days)"}]
```

# Selected parent result

```json
{"mae": 433.0751990049636, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Bounded backtested lag-stratified seasonal Ridge.

Mechanism: For each lag L in [14, 161, 168, 175, 182, 189, 196, 203],
build training rows where d-L and d-364 are available (nearest within 3 days).
Features are [value(d-L), value(d-364), value(d-L-364 or 0)] with target
log1p(value(d)). At test time, the gap determines which L group to use.
Four candidates are generated: (1) last observation, (2) previous-year same-date,
(3) previous-year scaled by recent ratio, (4) Ridge prediction. Each is capped
to [0, 4*max(1, last, prev)]. A backtest on the 12 most recent same-lag targets
(with >= 5 training rows before them) selects the candidate with lowest MAE.
If no valid backtest exists, fall back to prev or last.

Applicability: Prevents the parent's unbounded expm1 extrapolation (MAE 1187735)
by capping outputs and using backtest-gated model selection. When seasonal
anchors are present, the forecast stays near simple seasonal estimates.

Deviation: None from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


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

    # Helper: get latest observation value on or before a given date
    def get_latest_val_on_or_before(target_date):
        """Get value of latest observation on or before target_date."""
        best_val = None
        for d in reversed(all_dates):
            if d <= target_date:
                best_val = date_to_val[d]
                break
        return best_val

    # Compute gap
    gap = (target_end_date - last_date).days

    # Choose current L from the released lag set
    L_values = [14, 161, 168, 175, 182, 189, 196, 203]
    if gap in L_values:
        current_L = gap
    else:
        best_L = None
        best_dist = 4
        for L in L_values:
            dist = abs(gap - L)
            if dist <= 3 and dist < best_dist:
                best_dist = dist
                best_L = L
        if best_L is not None:
            current_L = best_L
        else:
            # No matching lag: use fallback directly
            t364_date = target_end_date - pd.Timedelta(days=364)
            x_t364 = get_value(t364_date)
            x_last = date_to_val[last_date]
            if x_t364 is not None and np.isfinite(x_t364) and x_t364 >= 0:
                prediction = max(0.0, x_t364)
            elif x_last is not None and np.isfinite(x_last) and x_last >= 0:
                prediction = max(0.0, x_last)
            else:
                prediction = 0.0
            os.makedirs("./working", exist_ok=True)
            with open("./working/prediction.json", "w") as f:
                json.dump({"prediction": float(prediction)}, f)
            return

    # Key values for the live forecast
    x_last = date_to_val[last_date]  # last_for_d in live case

    # prev: value at target_end_date - 364
    t364_date = target_end_date - pd.Timedelta(days=364)
    x_prev = get_value(t364_date)
    if x_prev is None:
        x_prev = x_last  # fallback for cap computation

    # Compute ratio from up to 3 latest dates <= last_for_d with paired 364-day values
    def compute_ratio(last_for_d):
        """Compute ratio from up to 3 latest dates <= last_for_d with paired 364-day values."""
        pairs = []
        for d in reversed(all_dates):
            if d > last_for_d:
                continue
            d_364 = d - pd.Timedelta(days=364)
            val_d = date_to_val.get(d, None)
            val_d_364 = get_value(d_364)
            if val_d is not None and val_d_364 is not None and val_d_364 > 0:
                pairs.append((val_d, val_d_364))
            if len(pairs) >= 3:
                break
        if not pairs:
            return 1.0
        mean_current = np.mean([p[0] for p in pairs])
        mean_prev = np.mean([p[1] for p in pairs])
        if mean_prev == 0:
            return 1.0
        ratio = mean_current / mean_prev
        return float(np.clip(ratio, 0.25, 4.0))

    ratio = compute_ratio(last_date)

    # Build training rows for current_L
    train_rows = []
    for d in all_dates:
        d_L = d - pd.Timedelta(days=current_L)
        d_364 = d - pd.Timedelta(days=364)

        if d_L < first_date:
            continue

        val_d_L = get_value(d_L)
        if val_d_L is None:
            continue

        val_d_364 = get_value(d_364)
        if val_d_364 is None:
            continue

        d_L_364 = d_L - pd.Timedelta(days=364)
        val_d_L_364 = get_value(d_L_364)
        if val_d_L_364 is None:
            val_d_L_364 = 0.0

        y = np.log1p(date_to_val[d])
        features = [val_d_L, val_d_364, val_d_L_364]
        train_rows.append((d, features, y))

    # Live features for Ridge
    x_last364 = get_value(last_date - pd.Timedelta(days=364))
    if x_last364 is None:
        x_last364 = 0.0
    live_features = [x_last, x_prev, x_last364]

    # Cap function
    def cap(val, last_val, prev_val):
        """Cap value to [0, 4*max(1, last, prev)], replace nonfinite."""
        if val is None or not np.isfinite(val):
            if last_val is not None and np.isfinite(last_val):
                val = last_val
            else:
                val = 0.0
        cap_max = 4.0 * max(
            1.0,
            last_val if np.isfinite(last_val) else 0.0,
            prev_val if (prev_val is not None and np.isfinite(prev_val)) else 0.0,
        )
        return float(np.clip(val, 0.0, cap_max))

    # Build candidates
    cand_last = cap(x_last, x_last, x_prev)
    cand_prev = cap(x_prev, x_last, x_prev)
    cand_ratio = cap(x_prev * ratio, x_last, x_prev)

    # Ridge candidate
    cand_ridge = None
    use_ridge = len(train_rows) >= 10
    if use_ridge:
        X_train = np.array([r[1] for r in train_rows], dtype=np.float64)
        y_train = np.array([r[2] for r in train_rows], dtype=np.float64)

        means = X_train.mean(axis=0)
        stds = X_train.std(axis=0)

        def standardize(x, m, s):
            result = np.zeros_like(x, dtype=np.float64)
            for i in range(len(x)):
                if s[i] > 0:
                    result[i] = (x[i] - m[i]) / s[i]
            return result

        X_train_std = np.array(
            [standardize(row, means, stds) for row in X_train], dtype=np.float64
        )
        x_live_std = standardize(np.array(live_features, dtype=np.float64), means, stds)

        model = Ridge(alpha=1.0)
        model.fit(X_train_std, y_train)
        pred_log = float(model.predict(x_live_std.reshape(1, -1))[0])
        cand_ridge = float(np.expm1(pred_log))
        cand_ridge = cap(cand_ridge, x_last, x_prev)

    # Assemble candidate list
    candidates = [cand_last, cand_prev, cand_ratio]
    if use_ridge:
        candidates.append(cand_ridge)

    # Backtest on the 12 most recent current-L targets with at least 5 training rows before them
    backtest_targets = []
    for d, features, y in train_rows:
        # Count training rows with target date < d
        train_before = [(td, fd, fy) for (td, fd, fy) in train_rows if td < d]
        if len(train_before) >= 5:
            backtest_targets.append((d, features, y, train_before))

    # Take the 12 most recent
    backtest_targets = backtest_targets[-12:]

    if len(backtest_targets) > 0:
        # Compute MAE for each candidate
        n_cands = len(candidates)
        maes = [0.0] * n_cands
        valid_count = 0

        for d, features, y_actual, train_before in backtest_targets:
            actual = np.expm1(y_actual)  # convert back from log1p

            # last_for_d: latest obs <= d - current_L
            d_L = d - pd.Timedelta(days=current_L)
            last_for_d = get_latest_val_on_or_before(d_L)
            if last_for_d is None:
                continue

            # prev: value at d - 364
            prev_val = get_value(d - pd.Timedelta(days=364))
            if prev_val is None:
                prev_val = last_for_d

            # ratio for this backtest date
            ratio_bt = compute_ratio(d_L)

            # Candidates for this backtest target
            c_last = cap(last_for_d, last_for_d, prev_val)
            c_prev = cap(prev_val, last_for_d, prev_val)
            c_ratio = cap(prev_val * ratio_bt, last_for_d, prev_val)

            bt_candidates = [c_last, c_prev, c_ratio]

            # Ridge for backtest
            if use_ridge:
                if len(train_before) >= 10:
                    X_bt = np.array([tb[1] for tb in train_before], dtype=np.float64)
                    y_bt = np.array([tb[2] for tb in train_before], dtype=np.float64)
                    means_bt = X_bt.mean(axis=0)
                    stds_bt = X_bt.std(axis=0)
                    X_bt_std = np.array(
                        [standardize(row, means_bt, stds_bt) for row in X_bt],
                        dtype=np.float64,
                    )
                    x_bt_std = standardize(
                        np.array(features, dtype=np.float64), means_bt, stds_bt
                    )
                    model_bt = Ridge(alpha=1.0)
                    model_bt.fit(X_bt_std, y_bt)
                    pred_log_bt = float(model_bt.predict(x_bt_std.reshape(1, -1))[0])
                    c_ridge_bt = float(np.expm1(pred_log_bt))
                    c_ridge_bt = cap(c_ridge_bt, last_for_d, prev_val)
                else:
                    # Not enough rows for Ridge at this backtest point; use last as substitute
                    c_ridge_bt = c_last
                bt_candidates.append(c_ridge_bt)

            # Accumulate MAE
            for i in range(n_cands):
                maes[i] += abs(bt_candidates[i] - actual)
            valid_count += 1

        if valid_count > 0:
            for i in range(n_cands):
                maes[i] /= valid_count

            # Select candidate with lowest MAE, ties -> earlier candidate
            best_idx = 0
            best_mae = maes[0]
            for i in range(1, n_cands):
                if maes[i] < best_mae:
                    best_mae = maes[i]
                    best_idx = i

            prediction = candidates[best_idx]
        else:
            # No valid backtest targets
            if x_prev is not None and np.isfinite(x_prev) and x_prev >= 0:
                prediction = cand_prev
            else:
                prediction = cand_last
    else:
        # No backtest targets at all
        if x_prev is not None and np.isfinite(x_prev) and x_prev >= 0:
            prediction = cand_prev
        else:
            prediction = cand_last

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    if prediction < 0.0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```
