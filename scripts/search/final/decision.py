"""Intervene once at step five, then return to Greedy on every path."""

from collections import Counter
from itertools import permutations
from math import inf

import numpy as np
import pandas as pd

from archive import EPS, OUTPUT, TREE, read, require, write_csv
from nir_search.child_order import reorder_children

ACTIONS = ("greedy", "deeper", "same_parent", "second_branch", "other_random")
GROUP = TREE + ["mode", "budget"]


def paths(tree, exact):
    nodes = tree.nodes
    root = tree.root_id
    base = nodes[root].mae
    horizon = 10 if exact else 20

    def loss(key):
        value = nodes[key].mae
        return value if value is not None else inf

    def price(key):
        return len(tree.planning_usage.get(key, ()))

    def visit(seen, weight, planning, action, forced):
        step = len(seen) - 1
        if step == horizon or (exact and step == 5):
            best = min(seen, key=loss)
            yield dict(
                action=action,
                budget=step,
                fourth=seen[4],
                hit4=loss(seen[4]) < base,
                probability=weight,
                gain=100 * (1 - loss(best) / base),
                improved=loss(best) < base,
                winner_depth=nodes[best].depth,
                depth=max(nodes[k].depth for k in seen),
                changed=nodes[seen[5]].parent_id in seen[1:4]
                and nodes[seen[5]].parent_id != nodes[seen[4]].parent_id,
                planning=planning,
                requests=planning + step,
            )
        if step == horizon:
            return
        if forced is None:
            # Only revealed parent links and the public branching limits inform Greedy.
            expanded = Counter(nodes[k].parent_id for k in seen)
            eligible = (
                k
                for k in seen
                if nodes[k].depth < tree.max_depth
                and expanded[k]
                < (tree.root_branch_factor if k == root else tree.branch_factor)
            )
            parent = min(eligible, key=loss)
        else:
            parent = forced
        children = [c for c in nodes[parent].children if c not in seen]
        require(bool(children), "Unavailable action")
        if len(children) == len(nodes[parent].children):
            planning += price(parent)
        options = children if exact else children[:1]
        for child in options:
            yield from visit(
                (*seen, child), weight / len(options), planning, action, None
            )

    roots = nodes[root].children
    require(len(roots) == 3 and min(map(loss, roots)) >= base, "Expected H=0")
    orders = list(permutations(roots)) if exact else [roots]
    for order in orders:
        first, second, third = sorted(order, key=loss)
        fourths = nodes[first].children
        if not exact:
            fourths = fourths[:1]
        for fourth in fourths:
            seen = (root, *order, fourth)
            for name, parents in zip(
                ACTIONS,
                [(None,), (fourth,), (first,), (second,), (second, third)],
                strict=True,
            ):
                weight = 1 / (len(orders) * len(fourths) * len(parents))
                for parent in parents:
                    yield from visit(
                        seen, weight, price(root) + price(first), name, parent
                    )


def calculate(trees, folder):
    rows = []
    for tid, (series, region, tree) in sorted(trees.items()):
        root = tree.nodes[tree.root_id]
        if any(
            tree.nodes[c].mae is not None and tree.nodes[c].mae < root.mae
            for c in root.children
        ):
            continue
        meta = dict(series=series, region=region, tree_id=tid)
        for seed in range(-2, 200):
            mode = "exact" if seed == -2 else "stored" if seed == -1 else "shuffled"
            source = (
                tree if seed < 0 else reorder_children(tree, mode="shuffled", seed=seed)
            )
            for row in paths(source, seed == -2):
                rows.append(dict(**meta, mode=mode, order=seed, **row))
    frame = pd.DataFrame(rows)
    require(frame.tree_id.nunique() == 8, "H=0 tree count")
    keys = GROUP + ["action", "order"]
    mass = frame.groupby(keys).probability.sum()
    require(
        len(mass) == 8 * 5 * 203 and np.allclose(mass, 1, rtol=0, atol=EPS),
        "Decision mass",
    )
    metrics = [
        "gain",
        "improved",
        "winner_depth",
        "depth",
        "changed",
        "planning",
        "requests",
        "hit4",
    ]
    frame[metrics] = frame[metrics].mul(frame.probability, axis=0)
    by_order = frame.groupby(keys)[metrics].sum().reset_index()
    averages = by_order.groupby(GROUP + ["action"])[metrics].mean().reset_index()
    ref = read(OUTPUT / "policies.csv").query(
        "scenario=='original' and unit=='reveals'"
    )
    for action, policy, budgets in [
        ("greedy", "greedy", [5, 10, 20]),
        ("deeper", "best_branch", [5]),
    ]:
        actual = averages.query("action==@action and budget in @budgets")
        match = actual.merge(ref[ref.policy == policy], on=GROUP, validate="one_to_one")
        require(len(match) == len(actual), "Decision coverage")
        for col in ["gain", "requests"]:
            require(
                np.allclose(match[col + "_x"], match[col + "_y"], rtol=0, atol=EPS), col
            )
    wide = averages.pivot(index=GROUP, columns="action", values="gain").reset_index()
    wide["delta"] = wide.second_branch - wide.deeper
    wide["hit4"] = (
        averages.groupby(GROUP)
        .hit4.mean()
        .reindex(pd.MultiIndex.from_frame(wide[GROUP]))
        .values
    )
    summaries = []
    for (series, mode, budget), part in wide.groupby(["series", "mode", "budget"]):
        for omit in [
            "none",
            *sorted(part.region.unique()),
            *(["florida-001"] if series == "new" else []),
        ]:
            sample = (
                part[~part.tree_id.str.endswith("florida-root-full-001")]
                if omit == "florida-001"
                else part[part.region != omit]
            )
            summaries.append(
                dict(
                    series=series,
                    mode=mode,
                    budget=budget,
                    omit=omit,
                    trees=len(sample),
                    wins=sum(sample.delta > EPS),
                    ties=sum(abs(sample.delta) <= EPS),
                    losses=sum(sample.delta < -EPS),
                    median=sample.delta.median(),
                    minimum=sample.delta.min(),
                    maximum=sample.delta.max(),
                    **sample[[*ACTIONS, "delta"]].mean().to_dict(),
                )
            )
    for name, table in [
        ("decision_orders.csv.gz", by_order),
        ("decision.csv", averages),
        ("decision_trees.csv", wide),
        ("decision_summary.csv", pd.DataFrame(summaries)),
    ]:
        write_csv(table, folder / name)
    print("Verified five actions on eight trees", flush=True)
