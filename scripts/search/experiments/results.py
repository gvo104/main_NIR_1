"""Aggregate paired effects, preserving the original tree as the unit of analysis."""

import numpy as np
import pandas as pd

from stage8 import OUTPUT, read, require, write_csv
from stage8_search import EPS
from transfer import transfer, TREE


def paired(rows, grouping, metrics):
    output = []
    for group, part in rows.groupby(grouping):
        for metric in metrics:
            for omit in ["none", *sorted(part.region.unique())]:
                values = part.loc[part.region != omit, metric]
                output.append(
                    dict(
                        zip(grouping, group),
                        metric=metric,
                        omit=omit,
                        trees=len(values),
                        mean=values.mean(),
                        median=values.median(),
                        minimum=values.min(),
                        maximum=values.max(),
                        wins=sum(values > EPS),
                        ties=sum(values.abs() <= EPS),
                        losses=sum(values < -EPS),
                    )
                )
    return pd.DataFrame(output)


def control_summary(rows, reference):
    base = rows[rows.control == "original"].set_index("tree_id")
    require(len(rows) == 6015 and len(base) == 15, "Control coverage")
    ref = reference.query("unit=='reveals' and budget==5 and mode=='exact'").set_index(
        ["tree_id", "policy"]
    )
    for name in ("greedy", "dfs", "futs"):
        require(
            np.allclose(
                base[name],
                ref.gain.unstack()[name].reindex(base.index),
                rtol=0,
                atol=EPS,
            ),
            name,
        )
    pairs = (
        read(OUTPUT / "pair_trees.csv")
        .query("scenario=='original' and subset=='all'")
        .set_index("tree_id")
    )
    require(
        np.allclose(
            base.prob_delta, pairs.prob_delta.reindex(base.index), rtol=0, atol=EPS
        ),
        "Pairs",
    )
    out = []
    for (tid, control), part in rows[rows.control != "original"].groupby(
        ["tree_id", "control"]
    ):
        original = base.loc[tid]
        require(set(part.seed) == set(range(200)) and len(part) == 200, "Control seeds")
        q = part.delta.quantile([0.05, 0.5, 0.95])
        out.append(
            dict(
                series=original.series,
                region=original.region,
                tree_id=tid,
                control=control,
                hit=original.hit,
                original=original.delta,
                control_mean=part.delta.mean(),
                p05=q.iloc[0],
                p50=q.iloc[1],
                p95=q.iloc[2],
                effect=original.delta - part.delta.mean(),
                original_prob=original.prob_delta,
                control_prob=part.prob_delta.mean(),
                prob_effect=original.prob_delta - part.prob_delta.mean(),
                original_gain=original.gain_delta,
                control_gain=part.gain_delta.mean(),
                gain_effect=original.gain_delta - part.gain_delta.mean(),
                matches=part.match.mean(),
                ties=part.tie.mean(),
                below_original=(part.delta < original.delta - EPS).mean(),
            )
        )
    trees = pd.DataFrame(out)
    return dict(
        control_trees=trees,
        control_summary=paired(
            trees, ["series", "control"], ["effect", "prob_effect", "gain_effect"]
        ),
    )


def shape_summary(rows, reference):
    keys = TREE + ["form", "variant", "mode", "budget"]
    require(len(rows) == 15 * 206 * 12, "Shape coverage")
    missing = rows[~rows.available]
    require(
        len(missing) == 15 * 200 * 6
        and missing.form.eq("width1").all()
        and missing.budget.eq(20).all(),
        "Unavailable budgets",
    )
    for col in [
        "gain",
        "gap",
        "winner_depth",
        "winner_at_limit",
        "reached_limit",
        "mae",
    ]:
        rows[col] = pd.to_numeric(rows[col])
    source = rows[rows.form == "original"]
    ref = reference[
        (reference.unit == "reveals")
        & reference.policy.isin(["greedy", "dfs", "futs"])
        & (
            ((reference["mode"] == "exact") & reference.budget.isin([5, 10]))
            | ((reference["mode"] != "exact") & (reference.budget == 20))
        )
    ]
    base = source.merge(
        ref, on=TREE + ["budget", "mode", "policy"], validate="one_to_one"
    )
    require(
        len(base) == len(source)
        and np.allclose(base.gain_x, base.gain_y, rtol=0, atol=EPS),
        "Shape baseline",
    )
    valid = rows[rows.available].copy()
    require(
        (valid.gap >= -EPS).all()
        and (valid.winner_at_limit <= valid.reached_limit + EPS).all(),
        "Invalid depth or gap",
    )
    wide = valid.pivot(
        index=keys + ["hit"], columns="policy", values="gain"
    ).reset_index()
    wide["delta"] = wide.greedy - wide.dfs
    wide["match"] = (wide.delta * (2 * wide.hit.astype(int) - 1) > EPS).astype(int)
    wide["leader"] = np.select(
        [wide.delta > EPS, wide.delta < -EPS], ["greedy", "dfs"], default="tie"
    )
    original = wide[wide.form == "original"][
        TREE + ["mode", "budget", "delta", "hit", "leader"]
    ]
    result = wide.merge(
        original,
        on=TREE + ["mode", "budget"],
        suffixes=("", "_original"),
        validate="many_to_one",
    )
    result["hit_changed"] = result.hit != result.hit_original
    result["leader_changed"] = result.leader != result.leader_original
    result["effect"] = result.delta - result.delta_original
    group = TREE + ["form", "mode", "budget"]
    trees = (
        result.groupby(group)[
            [
                "greedy",
                "dfs",
                "futs",
                "delta",
                "match",
                "effect",
                "hit_changed",
                "leader_changed",
            ]
        ]
        .mean()
        .reset_index()
    )
    summary = paired(trees, ["series", "form", "mode", "budget"], ["delta", "effect"])
    counts = (
        result.groupby(group + ["hit_changed"])
        .agg(
            variants=("variant", "size"),
            switches=("leader_changed", "sum"),
            matches=("match", "sum"),
        )
        .reset_index()
    )
    metrics = ["gain", "gap", "winner_depth", "winner_at_limit", "reached_limit"]
    by_tree = valid.groupby(group + ["policy"])[metrics].mean().reset_index()
    overall = (
        by_tree.groupby(["series", "form", "mode", "budget", "policy"])[metrics]
        .mean()
        .reset_index()
    )
    return dict(
        shape_contrasts=result,
        shape_trees=trees,
        shape_summary=summary,
        shape_changes=counts,
        shape_metrics=overall,
    )


def depth_summary(frame):
    require(len(frame) == 15 * 5 * 200, "Depth coverage")
    keys = TREE + ["depth"]
    trees = (
        frame.groupby(keys)
        .agg(
            size=("size", "first"),
            successful=("successful", "first"),
            best=("best", "first"),
            median=("median", "first"),
            worst=("worst", "first"),
            fraction=("fraction", "first"),
            sample_best=("sample_best", "mean"),
            sample_gain=("sample_gain", "mean"),
            sample_fraction=("sample_fraction", "mean"),
            p05=("sample_gain", lambda x: x.quantile(0.05)),
            p95=("sample_gain", lambda x: x.quantile(0.95)),
        )
        .reset_index()
    )
    return trees


def probe_summary(rows, reference):
    require(len(rows) == 15 * 10 * 7, "Probe coverage")
    keys = TREE + ["unit", "budget"]
    wide = rows.pivot(
        index=keys + ["hit"], columns="policy", values="gain"
    ).reset_index()
    require(
        np.allclose(wide.first1, wide.best1, rtol=0, atol=EPS),
        "One probe must coincide",
    )
    one = rows[rows.policy.isin(["first1", "best1"])].pivot(
        index=keys,
        columns="policy",
        values=["requests", "depth", "winner_depth", "probes"],
    )
    for metric in ("requests", "depth", "winner_depth", "probes"):
        require(
            np.allclose(one[metric].first1, one[metric].best1, atol=EPS, rtol=0), metric
        )
    old = reference.query(
        "mode=='exact' and policy in ['early','best_branch','greedy','dfs'] and (unit=='requests' or budget in [5,10])"
    )
    base = rows[rows.policy.isin(["first3", "best3", "greedy", "dfs"])].copy()
    base["policy"] = base.policy.replace({"first3": "early", "best3": "best_branch"})
    matched = base.merge(old, on=keys + ["policy"], validate="one_to_one")
    require(len(matched) == len(base) and len(base) == 420, "Probe baseline coverage")
    for col in ("gain", "reveals", "requests"):
        require(
            np.allclose(matched[col + "_x"], matched[col + "_y"], rtol=0, atol=EPS), col
        )
    require(
        (rows.requests >= rows.reveals - EPS).all()
        and (
            rows.query("unit=='requests'").requests
            <= rows.query("unit=='requests'").budget + EPS
        ).all(),
        "Probe cost",
    )
    wide["oracle"] = wide[["greedy", "dfs"]].max(axis=1)
    group = ["series", "unit", "budget"]
    baseline = wide.groupby(group)[["greedy", "dfs"]].mean().max(axis=1).rename("fixed")
    rows = rows.merge(wide[keys + ["oracle"]], on=keys).join(baseline, on=group)
    rows["vs_fixed"] = rows.gain - rows.fixed
    rows["oracle_gap"] = rows.oracle - rows.gain
    fields = [
        "gain",
        "reveals",
        "probes",
        "requests",
        "planning",
        "generation",
        "depth",
        "winner_depth",
        "fixed",
        "oracle",
        "vs_fixed",
        "oracle_gap",
    ]
    by_group = rows.groupby(group + ["hit", "policy"])[fields].mean().reset_index()
    overall = rows.groupby(group + ["policy"])[fields].mean().reset_index()
    effects = []
    for method in ("first", "best"):
        for k in (2, 3):
            wide[f"{method}_{k}_minus_{k-1}"] = (
                wide[f"{method}{k}"] - wide[f"{method}{k-1}"]
            )
            effects.append(f"{method}_{k}_minus_{k-1}")
    for k in (1, 2, 3):
        wide[f"best_minus_first_{k}"] = wide[f"best{k}"] - wide[f"first{k}"]
        effects.append(f"best_minus_first_{k}")
    return dict(
        probes=rows,
        probe_groups=by_group,
        probe_summary=overall,
        probe_effects=wide,
        probe_paired=paired(wide, group, effects),
        probe_fixed=compare_fixed(wide, group),
    )


def compare_fixed(wide, group):
    """Re-select the strongest fixed policy after omitting a region."""
    output = []
    for key, part in wide.groupby(group):
        for omit in ["none", *sorted(part.region.unique())]:
            sample = part[part.region != omit]
            fixed = (
                "greedy" if sample.greedy.mean() >= sample.dfs.mean() - EPS else "dfs"
            )
            for name in (
                "first1",
                "first2",
                "first3",
                "best1",
                "best2",
                "best3",
                "probe_greedy",
                "probe_dfs",
            ):
                differences = sample[name] - sample[fixed]
                output.append(
                    dict(
                        zip(group, key),
                        omit=omit,
                        policy=name,
                        fixed=fixed,
                        trees=len(sample),
                        mean=differences.mean(),
                        median=differences.median(),
                        minimum=differences.min(),
                        maximum=differences.max(),
                        wins=sum(differences > EPS),
                        ties=sum(differences.abs() <= EPS),
                        losses=sum(differences < -EPS),
                    )
                )
    return pd.DataFrame(output)


def build(output, tables, trees, data):
    reference = read(OUTPUT / "policies.csv").query("scenario=='original'")
    results = dict(
        controls=tables["controls"],
        shapes=tables["shapes"],
        depth=tables["depth"],
        depth_trees=depth_summary(tables["depth"]),
        **control_summary(tables["controls"], reference),
        **shape_summary(tables["shapes"], reference),
        **probe_summary(tables["probes"], reference),
        **transfer(trees, data),
    )
    results["transfer_summary"] = paired(
        results["transfer"], ["series", "rival"], ["gain", "test", "last28"]
    )
    for name, frame in results.items():
        suffix = ".csv.gz" if len(frame) > 2000 else ".csv"
        write_csv(frame, output / (name + suffix))
    from figures import plot

    plot(output, results)
