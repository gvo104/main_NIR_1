"""Controls on frozen scores and restrictions of the accessible tree."""

from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from itertools import combinations
from math import fsum
from random import Random
from statistics import median

from nir_search.stage7 import trajectories
from stage6_mechanisms import parent_pairs
from stage8_search import EPS, exact_paths
from probes import prefixes, probe_policy

POLICIES = ("greedy", "dfs", "futs")
SEEDS = range(200)


def rng_for(tree, experiment, seed, group):
    key = f"stage8|{tree.tree_id}|{experiment}|{seed}|{group}"
    return Random(int.from_bytes(sha256(key.encode()).digest(), "big"))


def root_hit(tree):
    root = tree.nodes[tree.root_id]
    return any(
        tree.nodes[c].mae is not None and tree.nodes[c].mae < root.mae
        for c in root.children
    )


def shuffle_scores(tree, control, seed):
    groups = defaultdict(list)
    nodes = tree.nodes
    if control == "level":
        for node in nodes.values():
            if node.depth >= 2 and node.mae is not None:
                groups[node.depth].append((node.node_id,))
    elif control == "packet":
        for node in nodes.values():
            if node.depth and node.children:
                mask = tuple(nodes[c].mae is None for c in node.children)
                groups[node.depth, mask].append(node.children)
    else:
        raise ValueError(control)
    result = dict(nodes)
    for group, targets in groups.items():
        targets.sort()
        sources = targets.copy()
        rng_for(tree, control, seed, group).shuffle(sources)
        for target, source in zip(targets, sources, strict=True):
            for dst, src in zip(target, source, strict=True):
                result[dst] = replace(
                    nodes[dst], mae=nodes[src].mae, score=nodes[src].score
                )
    shuffled = replace(tree, nodes=result)
    if root_hit(shuffled) != root_hit(tree):
        raise ValueError("Root signal changed")
    for key, node in nodes.items():
        other = result[key]
        if (node.depth <= 1 and node != other) or (node.mae is None) != (
            other.mae is None
        ):
            raise ValueError(key)
        if node != replace(other, mae=node.mae, score=node.score):
            raise ValueError(key)
    for depth in range(2, tree.max_depth + 1):

        def scores(source):
            return sorted(
                n.mae for n in source.values() if n.depth == depth and n.mae is not None
            )

        if scores(nodes) != scores(result):
            raise ValueError("Changed level distribution")
    return shuffled


def outcome(tree, paths):
    root = tree.nodes[tree.root_id]
    weights = [p["probability"] for p in paths]
    if abs(fsum(weights) - 1) > EPS:
        raise ValueError("Incomplete probability distribution")
    selected = [tree.nodes[p["node"]] for p in paths]
    mae = fsum(n.mae * w for n, w in zip(selected, weights, strict=True))
    return dict(
        gain=100 * (1 - mae / root.mae),
        mae=mae,
        gap=100 * (mae - tree.oracle_mae) / root.mae,
        winner_depth=fsum(n.depth * w for n, w in zip(selected, weights, strict=True)),
        winner_at_limit=fsum(
            w
            for n, w in zip(selected, weights, strict=True)
            if n.depth == tree.max_depth
        ),
    )


def control_row(tree, control, seed):
    gains = {p: outcome(tree, list(exact_paths(tree, p)))["gain"] for p in POLICIES}
    pairs = list(parent_pairs(tree))

    def diff(metric):
        return fsum(x["better_" + metric] - x["worse_" + metric] for x in pairs) / len(
            pairs
        )

    delta = gains["greedy"] - gains["dfs"]
    hit = root_hit(tree)
    return dict(
        control=control,
        seed=seed,
        hit=hit,
        **gains,
        delta=delta,
        match=int((2 * hit - 1) * delta > EPS),
        tie=int(abs(delta) <= EPS),
        pairs=len(pairs),
        prob_delta=100 * diff("prob"),
        gain_delta=diff("gain"),
    )


def controls(tree):
    yield control_row(tree, "original", -1)
    for control in ("level", "packet"):
        for seed in SEEDS:
            yield control_row(shuffle_scores(tree, control, seed), control, seed)


def restrict(tree, *, depth=5, roots=None, seed=None):
    """Prune the nodes and the associated resource records together."""
    nodes = {}

    def visit(key):
        node = tree.nodes[key]
        children = node.children
        if node.depth == depth:
            children = ()
        elif node.depth == 0 and roots is not None:
            children = roots
        elif node.depth and children and seed is not None:
            children = (rng_for(tree, "width", seed, key).choice(children),)
        nodes[key] = replace(node, children=children)
        for child in children:
            visit(child)

    visit(tree.root_id)
    return replace(
        tree,
        nodes=nodes,
        max_depth=depth,
        root_branch_factor=len(nodes[tree.root_id].children),
        branch_factor=1 if seed is not None else tree.branch_factor,
        planning_usage={
            k: v
            for k, v in tree.planning_usage.items()
            if k in nodes and nodes[k].children
        },
        generation_usage={k: v for k, v in tree.generation_usage.items() if k in nodes},
    )


def variants(tree):
    yield "original", -1, tree
    for depth in (3, 4):
        yield f"depth{depth}", -1, restrict(tree, depth=depth)
    for i, roots in enumerate(combinations(tree.nodes[tree.root_id].children, 2)):
        yield "root2", i, restrict(tree, roots=roots)
    for seed in SEEDS:
        yield "width1", seed, restrict(tree, seed=seed)


def shape_rows(tree):
    for form, variant, source in variants(tree):
        count = len(source.nodes) - 1
        if (
            count
            != {"original": 93, "depth3": 21, "depth4": 45, "root2": 62, "width1": 15}[
                form
            ]
        ):
            raise ValueError(form)
        meta = dict(
            form=form,
            variant=variant,
            hit=root_hit(source),
            candidates=count,
            roots=" ".join(source.nodes[source.root_id].children),
            oracle=source.oracle_mae,
        )
        for policy in POLICIES:
            paths = defaultdict(list)
            for path in prefixes(source, probe_policy(policy)):
                paths[path["budget"]].append(path)
            for budget, group in paths.items():
                yield dict(
                    **meta,
                    policy=policy,
                    budget=budget,
                    mode="exact",
                    available=True,
                    reached_limit=fsum(
                        x["probability"]
                        for x in group
                        if x["depth"] == source.max_depth
                    ),
                    **outcome(source, group),
                )
        if count < 20:
            for policy in POLICIES:
                for mode in ("shuffled", "stored"):
                    yield dict(
                        **meta, policy=policy, budget=20, mode=mode, available=False
                    )
            continue
        sampled = defaultdict(list)
        reached = set()
        for event in trajectories(source, POLICIES):
            key = event["policy"], event["order"]
            if event["depth"] == source.max_depth:
                reached.add(key)
            if event["step"] == 20:
                mode = "stored" if event["order"] < 0 else "shuffled"
                sampled[event["policy"], mode].append(
                    dict(
                        node=event["best"],
                        probability=1 if mode == "stored" else 1 / 200,
                        reached=key in reached,
                    )
                )
        for (policy, mode), group in sampled.items():
            yield dict(
                **meta,
                policy=policy,
                budget=20,
                mode=mode,
                available=True,
                reached_limit=fsum(x["probability"] for x in group if x["reached"]),
                **outcome(source, group),
            )


def depth_rows(tree):
    levels = {
        d: sorted(
            n.mae for n in tree.nodes.values() if n.depth == d and n.mae is not None
        )
        for d in range(1, tree.max_depth + 1)
    }
    size = min(map(len, levels.values()))
    baseline = tree.nodes[tree.root_id].mae
    for depth, values in levels.items():
        for seed in SEEDS:
            sample = rng_for(tree, "depth", seed, depth).sample(values, size)
            yield dict(
                depth=depth,
                seed=seed,
                size=size,
                successful=len(values),
                best=min(values),
                median=median(values),
                worst=max(values),
                sample_best=min(sample),
                sample_gain=100 * (1 - min(sample) / baseline),
                fraction=sum(x < baseline for x in values) / len(values),
                sample_fraction=sum(x < baseline for x in sample) / size,
            )
