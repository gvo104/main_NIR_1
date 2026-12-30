"""Rebuild the stage 8 tables and figures from the frozen selection and forecasts."""

from pathlib import Path
from tempfile import TemporaryDirectory
import math
import shutil

import pandas as pd
import numpy as np

from stage8 import (
    CODE,
    FIELDS,
    DATA,
    NEW,
    S7,
    OUTPUT,
    WORK,
    TEST,
    VALIDATION,
    series,
    load_datasets,
    CHOICES,
    checked,
    prior_weeks,
    prepare,
    read,
    require,
    sha256_file,
    write_csv,
    atomic_write_json,
    read_json,
    queue,
)
from stage8_search import KEY, EPS, contrasts, summaries


def score_weeks(weeks, datasets):
    """Check all forecast dates and reconstruct both seasonal scores from the facts."""
    results = []
    for (region, digest), part in weeks.groupby(CODE):
        folds = datasets[region].folds("test")
        part = part.sort_values("target_end_date")
        for field in FIELDS:
            require(
                part[field].tolist() == [getattr(f, field).isoformat() for f in folds],
                f"{region} {digest} {field}",
            )
        failed = part.status.eq("ERROR")
        require(part.status.isin(["PASS", "ERROR"]).all(), digest)
        require(not failed.any() or part.loc[failed, "error_type"].ne("").all(), digest)
        errors = []
        base = []
        for row, fold in zip(part.itertuples(), folds, strict=True):
            reference = abs(fold.truth - fold.history[-1][1])
            base.append(reference)
            if row.status == "ERROR":
                errors.append(reference)
                continue
            value = float(row.prediction)
            require(math.isfinite(value) and value >= 0, digest)
            error = abs(value - fold.truth)
            if hasattr(row, "absolute_error") and pd.notna(row.absolute_error):
                require(abs(float(row.absolute_error) - error) < 1e-8, digest)
            errors.append(error)
        if failed.any():
            errors = base
        results.append(
            dict(
                region=region,
                program_sha256=digest,
                successful=35 - int(failed.sum()),
                test_mae=math.fsum(errors) / 35,
                test=100 * (1 - math.fsum(errors) / sum(base)),
                last28=100 * (1 - math.fsum(errors[7:]) / sum(base[7:])),
            )
        )
    return pd.DataFrame(results)


def join_scores(choices, scores):
    joined = choices.merge(scores, on=CODE, how="left", validate="many_to_one")
    rows = []
    for group, part in joined.groupby(KEY):
        row = dict(zip(KEY, group))
        first = part.iloc[0]
        for field in ["hits", "root_gain", "mae", "baseline", "requests", "reveals"]:
            row[field] = first[field]
        row["gain"] = 100 * (1 - first.mae / first.baseline)
        row["deep_gain"] = 100 * (1 - first.deep_mae / first.baseline)
        row["missing_probability"] = part.loc[part.test.isna(), "probability"].sum()
        row["failed_probability"] = part.loc[part.successful < 35, "probability"].sum()
        for field in ("test", "last28", "test_mae"):
            row[field] = (part.probability * part[field]).sum(skipna=False)
        rows.append(row)
    return pd.DataFrame(rows), joined


def check_published(frame, pairs):
    original = frame[frame.scenario == "original"]
    for group, folder in [("development", S7), ("new", NEW / "validation")]:
        reference = read(folder / "tree.csv").rename(columns={"step": "budget"})
        part = original[
            (original.series == group) & original.policy.isin(reference.policy)
        ]
        actual = part[
            (part.unit == "reveals")
            & part.budget.isin([5, 10, 20])
            & ((part["mode"] != "exact") | (part.budget == 5))
        ]
        keys = ["tree_id", "policy", "budget", "mode"]
        matched = actual.merge(
            reference, on=keys, suffixes=("_new", "_old"), validate="one_to_one"
        )
        require(len(matched) == len(actual), group)
        require(
            np.allclose(matched.gain_new, matched.gain_old, rtol=0, atol=1e-8), group
        )
        sampled = matched[matched["mode"] != "exact"]
        require(
            np.allclose(
                sampled.requests_new,
                sampled.requests_old.astype(float),
                rtol=0,
                atol=1e-8,
            ),
            group,
        )
    old = read(DATA / "stage6/pairs.csv")
    sample = pairs[(pairs.series == "development") & (pairs.scenario == "original")]
    keys = ["tree_id", "better", "worse"]
    cols = keys + ["better_prob", "worse_prob", "better_gain", "worse_gain"]
    pd.testing.assert_frame_equal(
        sample[cols].sort_values(keys).reset_index(drop=True),
        old[cols].sort_values(keys).reset_index(drop=True),
    )
    for group, file in [
        ("development", DATA / "stage6/tree_results.csv"),
        ("new", NEW / "test/tree.csv"),
    ]:
        old = read(file).rename(
            columns=(
                {"step": "budget", "test_gain": "test"}
                if group == "development"
                else {"step": "budget", "gain": "test"}
            )
        )
        actual = original[
            (original.series == group)
            & (original["mode"] != "exact")
            & (original.unit == "reveals")
            & original.policy.isin(old.policy)
        ]
        matched = actual.merge(
            old, on=["tree_id", "policy", "budget", "mode"], suffixes=("_new", "_old")
        )
        require(len(matched) == len(actual), group)
        require(
            np.allclose(matched.test_new, matched.test_old, atol=1e-8, rtol=0), group
        )


def pair_tables(pairs, comparison):
    rows = []
    keys = ["series", "scenario", "region", "tree_id"]
    metrics = ["better_prob", "worse_prob", "better_gain", "worse_gain"]
    for subset, part in [
        ("all", pairs),
        ("no_errors", pairs[~pairs.error]),
        ("1–2", pairs[pairs.depth <= 2]),
        ("3–4", pairs[pairs.depth >= 3]),
        *((str(i), pairs[pairs.depth == i]) for i in range(1, 5)),
    ]:
        frame = part.groupby(keys)[metrics].mean()
        frame["pairs"] = part.groupby(keys).size()
        rows.append(frame.reset_index().assign(subset=subset))
    trees = pd.concat(rows, ignore_index=True)
    trees["prob_delta"] = 100 * (trees.better_prob - trees.worse_prob)
    trees["gain_delta"] = trees.better_gain - trees.worse_gain
    groups = trees.groupby(["series", "scenario", "subset"])
    overall = groups[metrics + ["prob_delta", "gain_delta"]].mean()
    overall["pairs"] = groups.pairs.sum()
    overall["trees"] = groups.size()
    overall["positive_probability"] = groups.prob_delta.apply(lambda s: sum(s > EPS))
    overall["positive_gain"] = groups.gain_delta.apply(lambda s: sum(s > EPS))
    sample = comparison[
        (comparison.scenario == "original")
        & (comparison.unit == "reveals")
        & (comparison.budget.isin([5, 10, 20]))
        & (
            (comparison["mode"] == "exact")
            | ((comparison["mode"] == "shuffled") & (comparison.budget == 20))
        )
    ]
    points = sample.merge(trees[trees.subset == "all"], on=keys)
    points["greedy_futs"] = points.greedy - points.futs
    correlations = []
    for (group, budget), part in points.groupby(["series", "budget"]):
        for metric in ("delta", "greedy_futs"):
            value = (
                part.prob_delta.corr(part[metric], method="spearman")
                if part[metric].nunique() > 1
                else None
            )
            correlations.append(
                dict(
                    series=group,
                    budget=budget,
                    comparison=metric,
                    rho=value,
                    trees=len(part),
                )
            )
    return trees, overall.reset_index(), points, pd.DataFrame(correlations)


def diagnostics(comparison, summary, joined, versions):
    keys = ["series", "scenario", "mode", "unit", "budget"]
    stats = []
    for group, part in comparison.groupby(keys):
        for metric in (
            "delta",
            "adaptation_vs_greedy",
            "adaptation_vs_dfs",
            "test_delta",
        ):
            values = part[metric]
            stats.append(
                dict(
                    zip(keys, group),
                    metric=metric,
                    trees=len(part),
                    covered=values.count(),
                    mean=values.mean(skipna=False),
                    median=values.median(skipna=False),
                    minimum=values.min(skipna=False),
                    maximum=values.max(skipna=False),
                    wins=sum(values > EPS),
                    ties=sum(values.abs() <= EPS),
                    losses=sum(values < -EPS),
                )
            )
    signals = (
        comparison.assign(hit=comparison.hits.gt(0))
        .groupby(keys + ["hit"])
        .agg(
            trees=("tree_id", "size"),
            matches=("match", "sum"),
            ties=("tie", "sum"),
            greedy=("greedy", "mean"),
            dfs=("dfs", "mean"),
            delta=("delta", "mean"),
            test_matches=("test_match", "sum"),
            test_covered=("test_delta", "count"),
        )
        .reset_index()
    )
    windows = summary[
        (summary.omit == "none") & summary.scenario.str.startswith("window_")
    ].copy()
    windows["exclude_from"] = windows.scenario.str[7:]
    windows["exclude_to"] = (
        pd.to_datetime(windows.exclude_from) + pd.Timedelta(days=21)
    ).dt.date
    sample = comparison[
        (comparison.unit == "reveals")
        & (comparison.budget == 5)
        & (comparison["mode"] == "exact")
    ]
    changes = sample.merge(versions, on=["series", "region", "tree_id", "scenario"])
    ref = changes[changes.scenario == "original"].set_index("tree_id")
    changes["hit_changed"] = changes.hits.gt(0) != changes.tree_id.map(ref.hits).gt(0)
    changes["leader_changed"] = np.sign(changes.delta) != np.sign(
        changes.tree_id.map(ref.delta)
    )
    changes["deep_match"] = changes.deep_delta * (2 * changes.hits.gt(0) - 1) > EPS
    window_trees = (
        changes[changes.scenario.str.startswith("window_")]
        .groupby(["series", "region", "tree_id"])
        .agg(
            windows=("scenario", "size"),
            matches=("match", "sum"),
            hit_changes=("hit_changed", "sum"),
            leader_changes=("leader_changed", "sum"),
        )
        .reset_index()
    )
    dist = joined[
        (joined.unit == "reveals") & (joined.budget == 5) & (joined["mode"] == "exact")
    ]
    base = (
        dist[dist.scenario == "original"]
        .set_index(["tree_id", "policy", "node"])
        .probability
    )
    shifts = []
    for (tid, policy, scenario), part in dist.groupby(
        ["tree_id", "policy", "scenario"]
    ):
        other = part.set_index("node").probability
        shift = 0.5 * base.loc[tid, policy].sub(other, fill_value=0).abs().sum()
        shifts.append(
            dict(
                tree_id=tid, policy=policy, scenario=scenario, distribution_shift=shift
            )
        )
    missing = joined.loc[
        joined.test.isna(), KEY + ["node", "program_sha256", "probability"]
    ].copy()
    missing["missing_weeks"] = 35
    return dict(
        paired=pd.DataFrame(stats),
        signals=signals,
        windows=windows,
        window_trees=window_trees,
        missing=missing,
        changes=changes,
        selection_shifts=pd.DataFrame(shifts),
    )


def build(folder):
    spec = checked(folder)
    data = load_datasets(series.protocol())
    choices = read(folder / CHOICES)
    pairs = read(folder / "pairs.csv")
    prior, published = prior_weeks()
    extra = read(folder / TEST)
    require(
        read_json(folder / "evaluation.json")
        == dict(
            selection=sha256_file(folder / "selection.json"),
            image=spec["image"],
            forecasts=sha256_file(folder / TEST),
        ),
        "Evaluation mismatch",
    )
    pending = queue(choices, published)
    require(
        set(map(tuple, extra[CODE].values)) == set(map(tuple, pending[CODE].values)),
        "Supplement coverage",
    )
    scores = score_weeks(pd.concat([prior, extra], ignore_index=True), data)
    checked_scores = published.merge(
        scores, on=CODE, validate="one_to_one", suffixes=("_old", "_new")
    )
    require(
        len(checked_scores) == len(published)
        and np.allclose(
            checked_scores.test_mae_old, checked_scores.test_mae_new, rtol=0, atol=1e-8
        ),
        "Published MAE",
    )
    frame, joined = join_scores(choices, scores)
    required = frame[
        (frame.scenario == "original")
        & (
            (frame.unit == "requests")
            | (
                (frame.budget == 5)
                & frame.policy.isin(["greedy", "dfs", "best_branch", "early"])
            )
        )
    ]
    require(required.missing_probability.eq(0).all(), "Missing required test results")
    require(
        len(frame[frame.unit == "requests"]) == 15 * 4 * 5, "Incomplete request caps"
    )
    check_published(frame, pairs)
    comparison = contrasts(frame)
    summary = summaries(comparison)
    trees, overall, points, correlations = pair_tables(pairs, comparison)
    tables = dict(
        programs=scores,
        policies=frame,
        contrasts=comparison,
        summary=summary,
        pair_trees=trees,
        pair_summary=overall,
        correlations=correlations,
        **diagnostics(comparison, summary, joined, read(folder / "versions.csv")),
    )
    for name, table in tables.items():
        write_csv(table, folder / (name + ".csv"))
    from stage8_plots import plot

    plot(folder, points, comparison, summary)
    atomic_write_json(
        folder / "manifest.json",
        dict(
            image=spec["image"],
            selection=sha256_file(folder / "selection.json"),
            sources={
                p.name: sha256_file(p)
                for p in sorted(Path(__file__).parent.glob("stage8*.py"))
            },
            outputs={
                p.name: sha256_file(p)
                for p in sorted(folder.iterdir())
                if p.is_file() and p.name != "manifest.json"
            },
        ),
    )


def publish(verify):
    with TemporaryDirectory(dir=WORK) as tmp:
        folder = Path(tmp)
        if verify:
            prepare(folder, OUTPUT / VALIDATION)
            for name in (TEST, "evaluation.json"):
                shutil.copyfile(OUTPUT / name, folder / name)
        else:
            for name in [
                *checked(WORK)["files"],
                "selection.json",
                TEST,
                "evaluation.json",
            ]:
                shutil.copyfile(WORK / name, folder / name)
        build(folder)
        if verify:
            require(
                {p.name for p in folder.iterdir()}
                == {p.name for p in OUTPUT.iterdir()},
                "Different output inventory",
            )
            for p in folder.iterdir():
                require(sha256_file(p) == sha256_file(OUTPUT / p.name), p.name)
            print("Verified all stage 8 files")
        else:
            OUTPUT.mkdir(parents=True, exist_ok=True)
            for p in sorted(folder.iterdir(), key=lambda p: p.name == "manifest.json"):
                p.replace(OUTPUT / p.name)
            print("Report data", OUTPUT)
