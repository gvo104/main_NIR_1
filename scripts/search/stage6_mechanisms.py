"""Counterfactual search on the stage 6 order archive."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from random import Random
from math import inf, sqrt
from statistics import mean
import argparse

import pandas as pd
from nir_search.models import SearchState
from nir_search.policies import make_policy
from nir_search.comparison import trajectory_seed
from dataclasses import replace
from stage6 import inputs, WORK, BUDGETS, read_json, require

COEFFICIENTS = (0, 0.25, 0.5, 1, 2, 4, 8)
CONTROL_SEED = 882


def parent_pairs(tree):
    nodes = tree.nodes
    baseline = nodes[tree.root_id].mae

    def loss(n):
        return nodes[n].mae if nodes[n].mae is not None else inf

    for ancestor in nodes.values():
        for a, b in combinations(ancestor.children, 2):
            if not nodes[a].children or loss(a) == loss(b) or inf in (loss(a), loss(b)):
                continue
            if loss(a) > loss(b):
                a, b = b, a
            best = loss(a)
            parent = ancestor
            while parent:
                best = min(best, loss(parent.node_id))
                parent = nodes.get(parent.parent_id)
            children = [[loss(child) for child in nodes[p].children] for p in (a, b)]
            gains = [
                [100 * max(0, best - v) / baseline for v in group] for group in children
            ]
            yield dict(
                tree_id=tree.tree_id,
                depth=nodes[a].depth,
                better=a,
                worse=b,
                error=any(inf in group for group in children),
                better_prob=mean(g > 0 for g in gains[0]),
                worse_prob=mean(g > 0 for g in gains[1]),
                better_gain=mean(gains[0]),
                worse_gain=mean(gains[1]),
                best_child_win=int(min(children[0]) < min(children[1]))
                - int(min(children[0]) > min(children[1])),
                best_gain_win=int(max(gains[0]) > max(gains[1]))
                - int(max(gains[0]) < max(gains[1])),
            )


class Search:
    """Only revealed nodes enter decision scores. Cache states shared by trajectories."""

    def __init__(self, tree, children):
        self.tree = tree
        self.children = children
        self.root = tree.root_id
        self.nodes = tree.nodes
        self.depth = {n: v.depth for n, v in self.nodes.items()}
        self.loss = {
            n: v.mae if v.mae is not None else inf for n, v in self.nodes.items()
        }
        self.baseline = self.loss[self.root]
        self.branches = {self.root: None}
        self.paths = {}
        for n in self.nodes:
            path = [n]
            while path[-1] != self.root:
                path.append(self.nodes[path[-1]].parent_id)
            self.paths[n] = path
            if n != self.root:
                self.branches[n] = path[-2]

    def start(self):
        return [self.root], {self.root: 0}, Counter(), self.baseline

    def reveal(self, state, parent):
        seen, eligible, visits, best = state
        index = eligible[parent]
        child = self.children[parent][index]
        if index + 1 == len(self.children[parent]):
            del eligible[parent]
        else:
            eligible[parent] += 1
        if self.depth[child] < self.tree.max_depth:
            eligible[child] = 0
        seen.append(child)
        visits.update(self.paths[child])
        return seen, eligible, visits, min(best, self.loss[child])

    def choose(self, state, policy, coefficient=1, ties=False):
        seen, eligible, visits, _ = state
        if policy == "greedy" or (ties and coefficient == 0):
            return min(eligible, key=self.loss.get)
        if policy == "dfs":
            return max(eligible, key=self.depth.get)
        if policy == "bfs":
            return min(eligible, key=self.depth.get)
        ranked = sorted(seen, key=self.loss.get, reverse=True)
        scores = {n: i for i, n in enumerate(ranked)}
        if ties:
            groups = defaultdict(list)
            for n in ranked:
                groups[self.loss[n]].append(scores[n])
            scores = {n: mean(groups[self.loss[n]]) for n in ranked}
        count = len(seen)
        scale = coefficient * sqrt(sum(visits.values())) / count
        return max(
            eligible,
            key=lambda n: scores[n] / max(count - 1, 1) + scale / (1 + visits[n]),
        )

    def run(
        self, policy, coefficient=1, ties=False, control=None, schedule=None, rng=None
    ):
        state = self.start()
        groups = []
        options = 0
        for step in range(1, 21):
            eligible = state[1]
            if control == "fixed":
                group = schedule[step - 1]
            else:
                parent = self.choose(state, policy, coefficient, ties)
                group = (self.depth[parent], eligible[parent])
            groups.append(group)
            if control:
                choices = [n for n in eligible if (self.depth[n], eligible[n]) == group]
                options += len(choices) > 1
                parent = rng.choice(choices) if len(choices) > 1 else choices[0]
            state = self.reveal(state, parent)
            if step in BUDGETS:
                yield step, tuple(state[0]), options, groups.copy()

    def hierarchical(self, policy, budget, seed):
        state = self.start()
        rng = Random(trajectory_seed(self.tree.tree_id, policy, seed))
        chooser = make_policy(policy)
        observed = {n: self.tree.observation(n, i) for i, n in enumerate(self.nodes)}
        for step in range(budget):
            seen, eligible, visits, _ = state
            nodes = tuple(
                replace(
                    observed[n],
                    discovery_index=i,
                    visits=visits[n],
                    revealed_children=eligible.get(n, len(self.children.get(n, ()))),
                )
                for i, n in enumerate(seen)
            )
            parent = chooser.select_parent(SearchState(nodes, 2, 5, 3, budget), rng)
            state = self.reveal(state, parent)
        return tuple(state[0])

    def metrics(self, seq):
        best = min(seq, key=self.loss.get)
        first = next(
            (i for i, n in enumerate(seq) if self.loss[n] < self.baseline), None
        )
        return dict(
            gain=100 * (1 - self.loss[best] / self.baseline),
            optimum=int(self.loss[best] == self.tree.oracle_mae),
            branches=len({self.branches[n] for n in seq[1:]}),
            depth=mean(self.depth[n] for n in seq[1:]),
            first=first,
            improved=int(first is not None),
            winner=best,
        )


def summarize(rows, keys):
    return (
        pd.DataFrame(rows)
        .groupby(keys, dropna=False)
        .mean(numeric_only=True)
        .reset_index()
    )


def mechanisms(tid):
    region, tree, _, folder, _ = next(
        item for item in inputs() if item[1].tree_id == tid
    )
    orders = read_json(folder / "orders.json")["orders"]
    pairs = list(parent_pairs(tree))
    original = tree.nodes[tree.root_id].children
    structure = dict(
        tree_id=tid,
        region=region,
        root_better=sum(
            tree.nodes[n].mae < tree.nodes[tree.root_id].mae for n in original
        ),
        first_depth=min(
            n.depth
            for n in tree.nodes.values()
            if n.mae is not None and n.mae < tree.nodes[tree.root_id].mae
        ),
    )
    controls = []
    grid = []
    comparisons = []
    rng = Random(trajectory_seed(tid, "control", CONTROL_SEED))
    for order in orders[2:]:
        search = Search(tree, order["children"])
        traces = {}
        for policy in ("greedy", "futs", "dfs", "bfs"):
            for budget, seq, _, schedule in search.run(policy):
                traces[policy, budget] = seq
                if policy in ("greedy", "futs") and budget == 20:
                    for mode in ("fixed", "adaptive"):
                        for _ in range(100):
                            for b, path, options, _ in search.run(
                                policy, control=mode, schedule=schedule, rng=rng
                            ):
                                controls.append(
                                    dict(
                                        policy=policy,
                                        mode=mode,
                                        budget=b,
                                        gain=search.metrics(path)["gain"],
                                        choice_rate=options / b,
                                    )
                                )
        for budget in BUDGETS:
            traces["bg_mcts", budget] = search.hierarchical("bg_mcts", budget, None)
            dfs = traces["dfs", budget]
            for name in ("greedy", "futs", "dfs", "bfs", "bg_mcts"):
                seq = traces[name, budget]
                metrics = search.metrics(seq)
                comparisons.append(
                    dict(
                        policy=name,
                        budget=budget,
                        **metrics,
                        same_dfs=int(seq == dfs),
                        winner_dfs=int(
                            metrics["winner"] == search.metrics(dfs)["winner"]
                        ),
                    )
                )
        for ties in (False, True):
            for coefficient in COEFFICIENTS:
                for budget, seq, _, _ in search.run("futs", coefficient, ties):
                    greedy = traces["greedy", budget]
                    if ties and coefficient == 0:
                        require(seq == greedy, "zero bonus tie control")
                    if not ties and coefficient == 1:
                        require(seq == traces["futs", budget], "FUTS")
                    grid.append(
                        dict(
                            ties=ties,
                            coefficient=coefficient,
                            budget=budget,
                            **search.metrics(seq),
                            same_decision=mean(
                                search.nodes[x].parent_id == search.nodes[y].parent_id
                                for x, y in zip(seq[1:], greedy[1:])
                            ),
                            same_path=int(seq == greedy),
                            overlap=len(set(seq[1:]) & set(greedy[1:])),
                        )
                    )
    results = {
        "pairs": pd.DataFrame(pairs),
        "structure": pd.DataFrame([structure]),
        "controls": summarize(controls, ["policy", "mode", "budget"]),
        "depth": summarize(comparisons, ["policy", "budget"]),
        "futs": summarize(grid, ["ties", "coefficient", "budget"]),
    }
    for name, frame in results.items():
        frame["tree_id"] = tid
        frame["region"] = region
        frame.to_csv(WORK / f"{name}-{tid}.csv", index=False)
    print("mechanisms", tid, flush=True)


def run_tasks(task, workers):
    ids = list(read_json(WORK / "manifest.json")["orders"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(task, ids))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run_tasks(mechanisms, args.workers)
