"""Evaluate all next actions on common states, keeping the continuation policy fixed."""

from collections import defaultdict, Counter
from random import Random
from statistics import mean
from stage6_mechanisms import (
    Search,
    run_tasks,
    inputs,
    WORK,
    read_json,
    trajectory_seed,
    require,
)
import pandas as pd


def action_values(search, state, action, policy, budget):
    seen, eligible, visits, best = state
    current = search.reveal((seen.copy(), eligible.copy(), visits.copy(), best), action)
    values = [current[-1]]
    while len(current[0]) <= budget:
        current = search.reveal(current, search.choose(current, policy))
        values.append(current[-1])
    return values


def compare(search, states, totals, budget):
    for path, counts in states.items():
        state = search.start()
        for child in path[1:]:
            state = search.reveal(state, search.nodes[child].parent_id)
        seen, eligible, _, best = state
        step = len(seen)
        if len(eligible) < 2:
            continue
        greedy = search.choose(state, "greedy")
        futs = search.choose(state, "futs")
        current = search.branches[seen[-1]]
        keep = []
        switch = []
        for action in eligible:
            branch = search.branches[search.children[action][eligible[action]]]
            (keep if branch == current else switch).append(action)
        for continuation in ("greedy", "futs"):
            outcomes = {
                action: action_values(search, state, action, continuation, budget)
                for action in eligible
            }
            for horizon in (1, 3, 5, 10, 20) if budget == 20 else ("end5",):
                index = (
                    5 - step
                    if horizon == "end5"
                    else horizon - 1 if horizon <= 5 else horizon - step
                )
                if index < 0 or index >= len(outcomes[greedy]):
                    continue
                g = outcomes[greedy][index]
                f = outcomes[futs][index]
                scale = 100 / search.baseline
                spread = (f - g) * scale
                first = outcomes[futs][0] - outcomes[greedy][0]
                both = bool(keep and switch)
                branch_diff = 0
                if both:
                    branch_diff = (
                        mean(outcomes[a][index] for a in switch)
                        - mean(outcomes[a][index] for a in keep)
                    ) * scale
                for origin, count in counts.items():
                    key = (origin, continuation, horizon, greedy != futs)
                    row = totals[key]
                    row["states"] += count
                    row["greedy_gain"] += count * (best - g) * scale
                    row["futs_gain"] += count * (best - f) * scale
                    row["greedy_win"] += count * (g < f)
                    row["futs_win"] += count * (g > f)
                    row["greedy_improved"] += count * (g < best)
                    row["futs_improved"] += count * (f < best)
                    row["greedy_loss_then_win"] += count * (first < 0 and spread > 0)
                    row["futs_loss_then_win"] += count * (first > 0 and spread < 0)
                    row["greedy_first_loss"] += count * (first < 0)
                    row["futs_first_loss"] += count * (first > 0)
                    row["branch_states"] += count * both
                    row["keep_minus_switch"] += count * branch_diff
                    row["greedy_regret"] += (
                        count * (g - min(v[index] for v in outcomes.values())) * scale
                    )
                    row["futs_regret"] += (
                        count * (f - min(v[index] for v in outcomes.values())) * scale
                    )


def decisions(tid, budget=20):
    region, tree, _, folder, _ = next(
        item for item in inputs() if item[1].tree_id == tid
    )
    archive = pd.read_csv(
        WORK / "choices.csv.gz",
        usecols=["tree_id", "order_id", "policy", "seed", "budget", "best_node_id"],
        keep_default_na=False,
    )
    archive = archive[
        (archive.tree_id == tid) & archive.policy.isin(["greedy", "futs", "random"])
    ]
    expected = archive.set_index(
        ["order_id", "policy", "seed", "budget"]
    ).best_node_id.to_dict()
    totals = defaultdict(Counter)
    for order in read_json(folder / "orders.json")["orders"][2:]:
        search = Search(tree, order["children"])
        states = defaultdict(Counter)
        for origin in ("greedy", "futs", "random"):
            for seed in range(100) if origin == "random" else [None]:
                rng = Random(trajectory_seed(tid, origin, seed))
                state = search.start()
                for step in range(1, budget + 1):
                    states[tuple(state[0])][origin] += 1
                    if origin == "random":
                        eligible = list(state[1])
                        parent = (
                            eligible[
                                min(
                                    int(rng.random() * len(eligible)), len(eligible) - 1
                                )
                            ]
                            if len(eligible) > 1
                            else eligible[0]
                        )
                    else:
                        parent = search.choose(state, origin)
                    state = search.reveal(state, parent)
                    if step in (5, 10, 20):
                        key = (
                            order["order_id"],
                            origin,
                            "" if seed is None else str(seed),
                            step,
                        )
                        require(
                            min(state[0], key=search.loss.get) == expected[key],
                            str(key),
                        )
        compare(search, states, totals, budget)
    rows = []
    for (origin, continuation, horizon, disagree), row in totals.items():
        record = dict(
            region=region,
            tree_id=tid,
            origin=origin,
            continuation=continuation,
            horizon=horizon,
            disagree=disagree,
            states=row["states"],
            branch_states=row["branch_states"],
        )
        for name, value in row.items():
            if name in record:
                continue
            denom = (
                row["branch_states"] if name == "keep_minus_switch" else row["states"]
            )
            record[name] = value / denom if denom else None
        rows.append(record)
    prefix = "decisions" if budget == 20 else "end5"
    pd.DataFrame(rows).to_csv(WORK / f"{prefix}-{tid}.csv", index=False)
    print("decisions", tid, flush=True)


def end5(tid):
    decisions(tid, 5)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--end5", action="store_true")
    args = parser.parse_args()
    if not args.end5:
        run_tasks(decisions, 2)
    run_tasks(end5, 2)
