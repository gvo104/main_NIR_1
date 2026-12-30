"""Exact distributions over revealed paths and paired comparisons on frozen trees."""

from collections import defaultdict
from dataclasses import replace
from math import fsum, isclose
from random import Random

import pandas as pd

from nir_search.models import SearchState
from nir_search.policies import make_policy
from nir_search.stage7 import trajectories, ORDERS
from nir_stage2.tree import sha256_file

POLICIES = ("greedy", "dfs", "best_branch", "early", "futs")
CAPS = range(8, 13)
KEY = ["series", "region", "tree_id", "scenario", "mode", "unit", "budget", "policy"]
EPS = 1e-9


def exact_paths(tree, name, *, steps=(5,), caps=()):
    """Integrate prefix outcomes once for all horizons of a budget-independent policy."""
    if name not in POLICIES:
        raise ValueError(name)
    policy = make_policy(name)
    root = tree.observation(tree.root_id, 0)
    rng = Random(0)
    outcomes = defaultdict(lambda: defaultdict(float))
    horizon = max((*steps, *caps))

    def record(unit, budget, weight, best, deep, step, cost):
        outcomes[unit, budget][best, deep, step, cost] += weight

    def visit(nodes, best, deep, cost, weight):
        step = len(nodes) - 1
        if step in steps:
            record("reveals", step, weight, best, deep, step, cost)
        if step == horizon:
            return
        state = SearchState(
            nodes, tree.branch_factor, tree.max_depth, tree.root_branch_factor, horizon
        )
        parent = policy.select_parent(state, rng)
        seen = {n.node_id: n for n in nodes}
        children = [c for c in tree.nodes[parent].children if c not in seen]
        price = 1
        if not seen[parent].revealed_children:
            price += len(tree.planning_usage.get(parent, ()))
        for cap in caps:
            if cost <= cap < cost + price:
                record("requests", cap, weight, best, deep, step, cost)
        if step >= max(steps, default=0) and cost + price > max(caps, default=0):
            return
        cursor = parent
        while cursor is not None:
            current = seen[cursor]
            seen[cursor] = replace(
                current,
                visits=current.visits + 1,
                revealed_children=current.revealed_children + (cursor == parent),
            )
            cursor = current.parent_id
        prefix = tuple(seen.values())
        for child in children:
            node = replace(tree.observation(child, step + 1), visits=1)
            improved = node.mae is not None and node.mae < best.mae
            improved_deep = (
                node.depth > 1 and node.mae is not None and node.mae < deep.mae
            )
            visit(
                (*prefix, node),
                node if improved else best,
                node if improved_deep else deep,
                cost + price,
                weight / len(children),
            )

    visit((root,), root, root, 0, 1.0)
    if set(outcomes) != {("reveals", b) for b in steps} | {
        ("requests", b) for b in caps
    }:
        raise ValueError("Missing budget")
    for (unit, budget), paths in outcomes.items():
        if not isclose(fsum(paths.values()), 1.0, abs_tol=1e-12):
            raise ValueError(
                f"Incomplete distribution: {tree.tree_id} {name} {unit} {budget}"
            )
        for (best, deep, step, cost), probability in paths.items():
            yield dict(
                unit=unit,
                budget=budget,
                node=best.node_id,
                deep=deep.node_id,
                reveals=step,
                requests=cost,
                probability=probability,
            )


def search(tree, meta, scenario="original"):
    root = tree.nodes[tree.root_id]
    hits = [
        root.mae - tree.nodes[c].mae
        for c in root.children
        if tree.nodes[c].mae is not None and tree.nodes[c].mae < root.mae
    ]
    common = dict(
        **meta,
        scenario=scenario,
        hits=len(hits),
        root_gain=100 * max(hits, default=0) / root.mae,
        baseline=root.mae,
    )
    original = scenario == "original"
    for policy in POLICIES:
        steps = range(2, 11) if original else (5,)
        caps = CAPS if original and policy != "futs" else ()
        for row in exact_paths(tree, policy, steps=steps, caps=caps):
            yield dict(**common, policy=policy, mode="exact", **row)
    if original:
        for event in trajectories(tree, POLICIES):
            if event["step"] in (5, 10, 20):
                stored = event["order"] < 0
                yield dict(
                    **common,
                    policy=event["policy"],
                    mode="stored" if stored else "shuffled",
                    unit="reveals",
                    budget=event["step"],
                    node=event["best"],
                    deep=event["best"],
                    reveals=event["step"],
                    requests=event["requests"],
                    probability=1 if stored else 1 / ORDERS,
                )


def aggregate(tree, rows, folder):
    """Keep cost and selection probabilities independent of the test lookup."""
    programs = {}
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in KEY)].append(row)
    for group in grouped.values():
        first = group[0]
        if abs(fsum(r["probability"] for r in group) - 1) > 1e-10:
            raise ValueError("Invalid probability mass")
        by_node = defaultdict(float)
        for r in group:
            by_node[r["node"]] += r["probability"]

        def expected(field):
            return fsum(r["probability"] * r[field] for r in group)

        def mae(field):
            return fsum(r["probability"] * tree.nodes[r[field]].mae for r in group)

        meta = {k: first[k] for k in KEY}
        for node, prob in sorted(by_node.items()):
            if node not in programs:
                programs[node] = sha256_file(folder / "nodes" / node / "candidate.py")
            yield dict(
                **meta,
                node=node,
                program_sha256=programs[node],
                probability=prob,
                hits=first["hits"],
                root_gain=first["root_gain"],
                baseline=first["baseline"],
                mae=mae("node"),
                deep_mae=mae("deep"),
                reveals=expected("reveals"),
                requests=expected("requests"),
            )


def contrasts(frame):
    """Fix the validation winner before comparing forecast errors on test."""
    keys = KEY[:-1]
    result = []
    for group, part in frame.groupby(keys, sort=True):
        policies = part.set_index("policy")
        g, d, a, e = (
            policies.loc[p] for p in ("greedy", "dfs", "best_branch", "early")
        )
        h = int(g.hits > 0)
        delta = g.gain - d.gain
        if h and max(abs(g.gain - a.gain), abs(g.gain - e.gain)) > EPS:
            raise ValueError("Root hit must switch to Greedy")
        row = dict(
            zip(keys, group),
            hits=g.hits,
            root_gain=g.root_gain,
            greedy=g.gain,
            dfs=d.gain,
            futs=policies.loc["futs", "gain"] if "futs" in policies.index else None,
            early=e.gain,
            best_branch=a.gain,
            delta=delta,
            match=int((2 * h - 1) * delta > EPS),
            tie=int(abs(delta) <= EPS),
            deep_delta=g.deep_gain - d.deep_gain,
            oracle=max(g.gain, d.gain),
            signal=g.gain if h else d.gain,
            adaptation_vs_greedy=a.gain - g.gain,
            adaptation_vs_dfs=a.gain - d.gain,
        )
        for field in ("test", "last28"):
            row[field + "_delta"] = g[field] - d[field]
            row[field + "_match"] = (
                int((2 * h - 1) * row[field + "_delta"] > EPS)
                if pd.notna(row[field + "_delta"])
                else None
            )
            for p in ("greedy", "dfs", "best_branch", "early"):
                row[field + "_" + p] = policies.loc[p, field]
        result.append(row)
    return pd.DataFrame(result)


def decompose(part):
    """O is an oracle over policies after averaging orders within each tree."""
    fixed = "greedy" if part.greedy.mean() >= part.dfs.mean() - EPS else "dfs"
    f, o, s, a, e = (
        part[k].mean() for k in (fixed, "oracle", "signal", "best_branch", "early")
    )
    if abs((o - a) - ((o - s) + (s - e) + (e - a))) > EPS:
        raise ValueError("Invalid decomposition")

    def complete_mean(col):
        return part[col].mean(skipna=False)

    return dict(
        trees=len(part),
        fixed=fixed,
        F=f,
        O=o,
        S=s,
        A=a,
        E=e,
        potential=o - f,
        signal_loss=o - s,
        probe_loss=s - e,
        branch_loss=e - a,
        vs_fixed=a - f,
        vs_greedy=a - part.greedy.mean(),
        vs_dfs=a - part.dfs.mean(),
        test_fixed=complete_mean("test_" + fixed),
        test_A=complete_mean("test_best_branch"),
        test_vs_fixed=complete_mean("test_best_branch")
        - complete_mean("test_" + fixed),
    )


def summaries(contrasts):
    rows = []
    keys = ["series", "scenario", "mode", "unit", "budget"]
    for group, part in contrasts.groupby(keys):
        for omit in ["none", *sorted(part.region.unique())]:
            sample = part[part.region != omit]
            rows.append(dict(zip(keys, group), omit=omit, **decompose(sample)))
    result = pd.DataFrame(rows)
    for field in ("vs_fixed", "vs_greedy"):
        result["stable_" + field] = result.groupby(keys)[field].transform("min") > EPS
    return result
