"""Paired decomposition on frozen validation trajectories."""

from collections import Counter
import numpy as np
import pandas as pd
from archive import BUDGETS, CODE, EPS, OUTPUT, POLICIES, TREE, read, require, write_csv
from nir_search.stage7 import trajectories

PATH = TREE + ["mode", "policy", "order"]
GROUP = ["series", "period", "mode", "policy", "budget"]
METRICS = [
    "gain",
    "best_seen",
    "oracle",
    "search",
    "selection",
    "selection_minus_search",
    "total",
    "found",
    "chose",
    "missed_baseline",
    "successful",
    "requests",
    "validation",
    "fallback",
]


def freeze(trees, folder):
    rows = []
    coverage = []
    for tid, (group, region, t) in sorted(trees.items()):
        valid = {k for k, n in t.nodes.items() if n.mae is not None}
        union = set()
        for e in trajectories(t, POLICIES):
            if e["step"] == 0:
                seen = []
            if e["node"] in valid:
                seen.append(e["node"])
            if e["step"] not in BUDGETS:
                continue
            if e["order"] >= 0 and e["step"] <= 10 and e["policy"] in ("greedy", "dfs"):
                union.update(seen)
            require(
                e["best"] == min(seen, key=lambda k: t.nodes[k].mae), "Winner mismatch"
            )
            rows.append(
                dict(
                    series=group,
                    region=region,
                    tree_id=tid,
                    policy=e["policy"],
                    order=e["order"],
                    mode="stored" if e["order"] < 0 else "shuffled",
                    budget=e["step"],
                    selected=e["best"],
                    seen=" ".join(seen),
                    successful=len(seen),
                    requests=e["requests"],
                    validation=e["gain"],
                )
            )
        coverage.append(
            dict(
                tree_id=tid,
                successful=len(valid),
                visited=len(union),
                missing=" ".join(sorted(valid - union)),
            )
        )
    paths = pd.DataFrame(rows)
    require(
        len(paths) == 45225 and not paths.duplicated(PATH + ["budget"]).any(),
        "Path coverage",
    )
    write_csv(paths, folder / "paths.csv.gz")
    write_csv(pd.DataFrame(coverage), folder / "reachable.csv")
    return paths


def decompose(gains, seen, selected, oracle):
    """Gains are relative to the same regional persistence MAE."""
    chosen = gains[selected]
    best = max(gains[k] for k in seen)
    search = oracle - best
    selection = best - chosen
    total = oracle - chosen
    require(
        min(search, selection) >= -EPS and abs(total - search - selection) < EPS,
        "Loss identity",
    )
    return dict(
        gain=chosen,
        best_seen=best,
        oracle=oracle,
        search=search,
        selection=selection,
        selection_minus_search=selection - search,
        total=total,
        found=search <= EPS,
        chose=total <= EPS,
        missed_baseline=best > EPS and chosen < -EPS,
    )


def losses(paths, nodes, scores):
    merged = nodes.merge(scores, on=CODE, how="left", validate="many_to_one")
    require(len(merged) == 1396 and merged.test.notna().all(), "Node coverage")
    rows = []
    for tid, part in paths.groupby("tree_id"):
        table = merged[merged.tree_id == tid].set_index("node")
        for period in ("test", "last28"):
            gains = table[period].to_dict()
            oracle = max(gains.values())
            incomplete = set(table.index[table.successful < 35])
            for row in part.itertuples(index=False):
                info = row._asdict()
                seen = info.pop("seen").split()
                rows.append(
                    dict(
                        **info,
                        period=period,
                        fallback=row.selected in incomplete,
                        **decompose(gains, seen, row.selected, oracle),
                    )
                )
    return pd.DataFrame(rows)


def transitions(frame):
    ordered = frame.sort_values(PATH + ["period", "budget"])
    groups = ordered.groupby(PATH + ["period"])
    diffs = groups[["gain", "search", "selection", "best_seen", "validation"]].diff()
    diff = diffs.dropna().copy()
    require(len(diff) == 60300 and (diff.search <= EPS).all(), "Non-nested budgets")
    require(
        (diff.gain + diff.search + diff.selection).abs().max() < EPS, "Change identity"
    )
    keys = ordered.loc[diff.index, PATH + ["period", "budget"]]
    diff["changed"] = ordered.selected.ne(groups.selected.shift()).loc[diff.index]
    diff["better_seen_worse_choice"] = (diff.best_seen > EPS) & (diff.gain < -EPS)
    diff["better_validation_worse_test"] = (diff.validation > EPS) & (diff.gain < -EPS)
    return keys.join(diff)


def summarize(trees, keys, metrics):
    rows = []
    for key, part in trees.groupby(keys):
        for omit in ["none", *sorted(part.region.unique())]:
            sample = part[part.region != omit]
            meta = dict(zip(keys, key))
            for metric in metrics:
                values = sample[metric]
                rows.append(
                    dict(
                        **meta,
                        omit=omit,
                        metric=metric,
                        trees=len(values),
                        mean=values.mean(),
                        median=values.median(),
                        minimum=values.min(),
                        maximum=values.max(),
                        positive=sum(values > EPS),
                        zero=sum(abs(values) <= EPS),
                        negative=sum(values < -EPS),
                    )
                )
    return pd.DataFrame(rows)


def contrasts(trees):
    keys = TREE + ["period", "mode", "budget"]
    metrics = ["gain", "search", "selection", "total", "requests"]
    wide = trees.pivot(index=keys, columns="policy", values=metrics)
    frames = []
    for name in ("greedy", "futs", "early", "best_branch"):
        for rival in ("dfs", "greedy"):
            if name == rival:
                continue
            diff = wide.xs(name, level="policy", axis=1) - wide.xs(
                rival, level="policy", axis=1
            )
            require(
                (diff.gain + diff.search + diff.selection).abs().max() < EPS,
                "Policy identity",
            )
            frames.append(diff.assign(policy=name, rival=rival).reset_index())
    result = pd.concat(frames, ignore_index=True)
    return result, summarize(result, GROUP + ["rival"], metrics)


def crosscheck(trees):
    keys = TREE + ["mode", "budget", "policy"]
    ref = read(OUTPUT / "policies.csv").query(
        "scenario=='original' and unit=='reveals' and mode!='exact'"
    )
    for period in ("test", "last28"):
        actual = trees[trees.period == period]
        matched = actual.merge(
            ref, on=keys, validate="one_to_one", suffixes=("", "_ref")
        )
        require(len(matched) == len(actual) == 450, "Reference coverage")
        for a, b in [
            ("validation", "gain_ref"),
            ("gain", period),
            ("requests", "requests_ref"),
        ]:
            require(
                np.allclose(matched[a], matched[b].astype(float), atol=EPS, rtol=0), b
            )


def cases(frame, paths, nodes, scores, weeks, data):
    """Largest mean selection losses, with within-tree weekly contributions."""
    sample = frame.query("period=='test' and mode=='shuffled'")
    ranking = sample.groupby(TREE).selection.mean().reset_index()
    top = ranking.sort_values("selection", ascending=False).groupby("series").head(3)
    records = nodes.merge(scores, on=CODE, validate="many_to_one")
    vectors = {}
    selected = []
    detail = []
    for t in top.itertuples():
        table = records[records.tree_id == t.tree_id].set_index("node")
        gains = table.test.to_dict()
        pairs = Counter()
        for r in paths[
            (paths.tree_id == t.tree_id) & (paths["mode"] == "shuffled")
        ].itertuples():
            best = max(r.seen.split(), key=gains.get)
            pairs[r.selected, best] += 1
        folds = data[t.region].folds("test")
        base = sum(abs(f.truth - f.history[-1][1]) for f in folds)

        def predictions(key):
            row = table.loc[key]
            if row.successful != 35:
                return [f.history[-1][1] for f in folds]
            digest = row.program_sha256
            code = (t.region, digest)
            if code not in vectors:
                match = weeks[
                    (weeks.region == t.region) & (weeks.program_sha256 == digest)
                ]
                vectors[code] = (
                    match.sort_values("target_end_date")
                    .prediction.astype(float)
                    .tolist()
                )
            return vectors[code]

        for (chosen, best), count in pairs.items():
            gap = gains[best] - gains[chosen]
            if gap <= EPS:
                continue
            meta = dict(
                series=t.series,
                tree_id=t.tree_id,
                region=t.region,
                chosen=chosen,
                best=best,
                frequency=count / sum(pairs.values()),
            )
            selected.append(
                dict(**meta, loss=gap, contribution=gap * meta["frequency"])
            )
            for f, x, y in zip(
                folds, predictions(chosen), predictions(best), strict=True
            ):
                value = 100 * (abs(x - f.truth) - abs(y - f.truth)) / base
                detail.append(
                    dict(
                        **meta,
                        date=str(f.target_end_date),
                        truth=f.truth,
                        persistence=f.history[-1][1],
                        chosen_prediction=x,
                        best_prediction=y,
                        lag=(f.target_end_date - f.history[-1][0]).days,
                        contribution=value * meta["frequency"],
                    )
                )
    weekly = pd.DataFrame(detail)
    total = weekly.groupby("tree_id").contribution.sum()
    require(
        np.allclose(total.reindex(top.tree_id), top.selection, atol=EPS, rtol=0),
        "Weekly identity",
    )
    return pd.DataFrame(selected), weekly


def analyze(folder, paths, nodes, scores, weeks, data):
    frame = losses(paths, nodes, scores)
    trees = frame.groupby(GROUP + ["region", "tree_id"])[METRICS].mean().reset_index()
    crosscheck(trees)
    change = transitions(frame)
    metrics = [k for k in change if k not in PATH + ["period", "budget"]]
    by_tree = (
        change.groupby(GROUP + ["region", "tree_id"])[metrics].mean().reset_index()
    )
    paired, summary = contrasts(trees)
    pairs, weekly = cases(frame, paths, nodes, scores, weeks, data)
    results = {
        "losses.csv.gz": frame,
        "trees.csv": trees,
        "summary.csv": summarize(trees, GROUP, METRICS),
        "transitions.csv.gz": change,
        "changes.csv": by_tree,
        "change_summary.csv": summarize(by_tree, GROUP, metrics),
        "paired.csv": paired,
        "paired_summary.csv": summary,
        "cases.csv": pairs,
        "case_weeks.csv.gz": weekly,
    }
    for name, table in results.items():
        write_csv(table, folder / name)
    return trees, by_tree, paired
