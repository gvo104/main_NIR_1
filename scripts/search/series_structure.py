"""Measure parent-child association and the allocation of search across branches."""

import csv
import json
from collections import Counter, defaultdict
from statistics import mean

from scipy.stats import spearmanr

from nir_search.reporting import write_csv
from series import BUDGETS, OUTPUT, input_file, inputs, load_trees, require


def tree_structure(tid, tree):
    nodes = tree["nodes"]
    edges = [
        (nodes[n["parent_id"]]["mae"], n["mae"])
        for n in nodes.values()
        if n["parent_id"]
        and n["mae"] is not None
        and nodes[n["parent_id"]]["mae"] is not None
    ]
    rho = spearmanr(*zip(*edges)).statistic
    best = min(
        (n for n in nodes.values() if n["mae"] is not None),
        key=lambda n: (n["mae"], n["node_id"]),
    )
    path = [best]
    while path[-1]["parent_id"]:
        path.append(nodes[path[-1]["parent_id"]])
    path.reverse()
    scores = [n["mae"] for n in path]
    return dict(
        region=tree["region"],
        tree_id=tid,
        edges=len(edges),
        spearman=rho,
        improving_edges=sum(c < p for p, c in edges),
        oracle_path=" > ".join(n["node_id"] for n in path),
        path_mae=" > ".join(
            f"{score:.2f}" if score is not None else "error" for score in scores
        ),
        deteriorations=sum(
            b > a for a, b in zip(scores, scores[1:]) if a is not None and b is not None
        ),
        unique_ratio=read_json_ratio(tree),
    )


def read_json_ratio(tree):
    return json.loads((tree["path"] / "analysis.json").read_text())[
        "unique_vector_ratio"
    ]


def branch_allocation(trees):
    totals = defaultdict(list)
    for name, _, orders in inputs():
        if orders:
            continue
        with input_file(name, "trajectories.jsonl") as file:
            for line in file:
                run = json.loads(line)
                tid = run["tree_id"]
                tree = trees[tid]
                root = tree["root"]
                branches = tree["nodes"][root]["children"]
                branch_of = {}
                counts = Counter()
                for event in run["events"][1:]:
                    node = event["revealed_node"]["node_id"]
                    parent = event["parent_id"]
                    branch_of[node] = node if parent == root else branch_of[parent]
                    counts[branch_of[node]] += 1
                    step = event["step"]
                    if step in BUDGETS and run.get("planned_budget", step) == step:
                        totals[tid, run["policy"], step].append(
                            [counts[c] for c in branches]
                        )
    result = []
    for (tid, policy, budget), rows in sorted(totals.items()):
        require(all(sum(row) == budget for row in rows), f"{tid}: branch total")
        result.append(
            dict(
                region=trees[tid]["region"],
                tree_id=tid,
                policy=policy,
                budget=budget,
                **{
                    f"branch_{i}": mean(values)
                    for i, values in enumerate(zip(*rows), 1)
                },
            )
        )
    require(len(result) == 189, "Missing allocations")
    return result


def main():
    trees = load_trees()
    structure = [tree_structure(tid, tree) for tid, tree in trees.items()]
    with (OUTPUT / "tree_summary.csv").open(newline="") as file:
        scores = {
            (r["tree_id"], int(r["budget"]), r["policy"]): float(r["improvement_pct"])
            for r in csv.DictReader(file)
        }
    for row in structure:
        tid = row["tree_id"]
        for budget in BUDGETS:
            row[f"greedy_minus_futs_pp_{budget}"] = (
                scores[tid, budget, "greedy"] - scores[tid, budget, "futs"]
            )
    write_csv(OUTPUT / "structure.csv", structure)
    write_csv(OUTPUT / "branches.csv", branch_allocation(trees))


if __name__ == "__main__":
    main()
