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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 370.45714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 532.7142857142857, "summary": "The value at the same calendar week in the previous year captures seasonal timing and magnitude. Expected to be a strong baseline in both lag regimes, especially for long lag where recent data is st | Annual Analogue (Same Calendar Week Last Year) forecaster for weekly NY influenza admissions.\n\nMechanism: The value at the same calendar week in the previous year (target_end_date - 364 days,\npreser"}, {"node_id": "n005", "status": "PASS", "mae": 698.3228605552474, "summary": "For short-lag origins, an exponential weighted average (half-life 4 weeks) of the last 8 weeks captures recent trend better than a single persistence value, reducing noise sensitivity. For long-lag  | Peak-scaled seasonal with EWMA for short-lag origins.\n\nMechanism:\n- Short-lag (lag_days <= 60): Exponential weighted moving average of the last 8 observations\n  with a half-life of 4 weeks (decay = "}]
```

# Selected parent result

```json
{"mae": 698.3228605552474, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Peak-scaled seasonal with EWMA for short-lag origins.

Mechanism:
- Short-lag (lag_days <= 60): Exponential weighted moving average of the last 8 observations
  with a half-life of 4 weeks (decay = 0.5^(1/4) per week). This captures recent trend
  while reducing sensitivity to single-week noise.
- Long-lag (lag_days > 60): Annual analogue (closest observation to target_end_date - 364d)
  scaled by the ratio of the most recent season peak to the prior season peak.
  This accounts for inter-annual severity variation in flu seasons.

Season detection: A 'season' is a contiguous period where admissions > 50, bounded by
gaps of 4+ consecutive weeks with admissions <= 50. The current (possibly incomplete)
season is included so that its peak-so-far can be compared to the prior season's peak.

Fallbacks:
- If only one season is identifiable (cannot compute ratio), use unadjusted annual analogue.
- If no annual analogue within ±28 days, use median of same month previous year,
  then median of all observations.
- Final clamp to max(0, value).

Deviation from direction: The direction says "most recent complete season peak." We interpret
this as the most recent season (including the current incomplete one) since even an incomplete
season has a well-defined peak-so-far that is meaningful for severity comparison. This is
necessary to produce the expected behavior on the control input where the 2023-2024 season
is still ongoing at the end of history.
"""

import json
import os
import numpy as np
import pandas as pd


def find_seasons(values, threshold=50, gap_weeks=4):
    """
    Identify seasons as contiguous periods where values > threshold,
    separated by gaps of at least gap_weeks consecutive observations <= threshold.

    Returns list of (start_idx, end_idx) inclusive tuples for each season.
    """
    n = len(values)
    if n == 0:
        return []

    active = values > threshold

    # Find all maximal active runs
    runs = []
    i = 0
    while i < n:
        if active[i]:
            start = i
            while i < n and active[i]:
                i += 1
            runs.append((start, i - 1))
        else:
            i += 1

    if not runs:
        return []

    # Merge runs separated by fewer than gap_weeks inactive observations
    merged = [runs[0]]
    for run in runs[1:]:
        prev_end = merged[-1][1]
        gap = run[0] - prev_end - 1  # number of inactive observations between
        if gap >= gap_weeks:
            merged.append(run)
        else:
            merged[-1] = (merged[-1][0], run[1])

    return merged


def compute_ewma(values, n_periods=8, half_life=4):
    """
    Compute weighted average of the last n_periods values.
    Most recent value gets weight 1, one week older gets decay, etc.
    decay = 0.5^(1/half_life) per week.
    """
    values = np.array(values, dtype=float)
    if len(values) == 0:
        return 0.0

    # Take last n_periods
    recent = values[-n_periods:] if len(values) >= n_periods else values
    n = len(recent)

    # Decay factor per week: after half_life weeks, weight is halved
    decay = 0.5 ** (1.0 / half_life)

    # recent[0] is oldest, recent[n-1] is most recent
    # Weight for recent[j] = decay^(n-1-j), so most recent gets decay^0 = 1
    exponents = np.arange(n - 1, -1, -1, dtype=float)
    weights = decay**exponents

    total_weight = np.sum(weights)
    if total_weight == 0:
        return float(np.mean(recent))

    forecast = np.sum(weights * recent) / total_weight
    return float(forecast)


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = df["date"]
    values = df["admissions"].values.astype(float)
    last_observed_date = dates.iloc[-1]

    # Compute lag in days
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 60:
        # SHORT-LAG: EWMA of last 8 observations
        forecast = compute_ewma(values, n_periods=8, half_life=4)
    else:
        # LONG-LAG: Peak-scaled annual analogue
        # Step a: Find annual analogue (closest to target_end_date - 364d)
        target_minus_1yr = target_end_date - pd.Timedelta(days=364)
        date_diff = (dates - target_minus_1yr).abs()

        annual_analogue = None

        # Try within ±14 days first
        mask_14 = date_diff <= pd.Timedelta(days=14)
        if mask_14.any():
            candidates = df[mask_14].copy()
            candidates["diff"] = (candidates["date"] - target_minus_1yr).abs()
            closest_idx = candidates["diff"].idxmin()
            annual_analogue = float(df.loc[closest_idx, "admissions"])

        # Try within ±28 days
        if annual_analogue is None:
            mask_28 = date_diff <= pd.Timedelta(days=28)
            if mask_28.any():
                candidates = df[mask_28].copy()
                candidates["diff"] = (candidates["date"] - target_minus_1yr).abs()
                closest_idx = candidates["diff"].idxmin()
                annual_analogue = float(df.loc[closest_idx, "admissions"])

        # Step b: Identify season peaks
        seasons = find_seasons(values, threshold=50, gap_weeks=4)

        peak_ratio = None
        if len(seasons) >= 2:
            recent_start, recent_end = seasons[-1]
            prior_start, prior_end = seasons[-2]
            recent_peak = float(np.max(values[recent_start : recent_end + 1]))
            prior_peak = float(np.max(values[prior_start : prior_end + 1]))

            if prior_peak > 0:
                peak_ratio = recent_peak / prior_peak
                # Clip to [0.5, 3.0] to avoid extreme scaling
                peak_ratio = max(0.5, min(3.0, peak_ratio))

        # Step c: Apply scaling
        if annual_analogue is not None:
            if peak_ratio is not None:
                forecast = annual_analogue * peak_ratio
            else:
                # Fallback: only one season identifiable
                forecast = annual_analogue
        else:
            # No annual analogue found; use further fallbacks
            target_month = target_end_date.month
            prev_year = target_end_date.year - 1

            mask_month_prev = (df["date"].dt.month == target_month) & (
                df["date"].dt.year == prev_year
            )
            if mask_month_prev.any():
                forecast = float(df.loc[mask_month_prev, "admissions"].median())
            else:
                mask_month = df["date"].dt.month == target_month
                if mask_month.any():
                    forecast = float(df.loc[mask_month, "admissions"].median())
                else:
                    forecast = float(np.median(values))

    # Clamp to nonnegative and ensure finite
    forecast = float(forecast)
    if not np.isfinite(forecast):
        forecast = float(np.median(values))
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"path": [{"mae": 370.45714285714286, "node_id": "n000"}, {"mae": 532.7142857142857, "node_id": "n001"}, {"mae": 698.3228605552474, "node_id": "n005"}], "reason": "mae_stagnation"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
