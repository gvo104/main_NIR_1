"""Root-only and internal-only permutations, paired with existing order results."""

from itertools import permutations
import pandas as pd
from stage6_mechanisms import (
    Search,
    run_tasks,
    inputs,
    WORK,
    read_json,
    require,
    BUDGETS,
    summarize,
)
from stage6 import POLICY_NAMES, DETERMINISTIC_POLICIES


def variants(tid):
    region, tree, _, folder, _ = next(
        item for item in inputs() if item[1].tree_id == tid
    )
    orders = read_json(folder / "orders.json")["orders"]
    original = orders[0]["children"]
    root = tree.root_id
    cases = [
        ("root", str(i), {**original, root: children})
        for i, children in enumerate(permutations(original[root]))
    ]
    cases.extend(
        ("internal", order["order_id"], {**order["children"], root: original[root]})
        for order in orders[2:]
    )
    archive = pd.read_csv(
        folder / "runs.csv",
        usecols=["order_id", "policy", "budget", "best_mae", "first_improvement_step"],
    )
    archive = archive[archive.order_id != "reverse"].copy()
    archive["gain"] = 100 * (1 - archive.best_mae / tree.nodes[root].mae)
    archive["improved"] = archive.first_improvement_step.notna()
    archive["variant"] = archive.order_id.map(
        lambda o: "stored" if o == "stored" else "both"
    )
    archive["first_branch"] = archive.order_id.map(
        {o["order_id"]: o["children"][root][0] for o in orders}
    )
    keys = ["variant", "order_id", "first_branch", "policy", "budget"]
    rows = []
    for variant, order_id, children in cases:
        search = Search(tree, children)
        for policy in POLICY_NAMES:
            seeds = [None] if policy in DETERMINISTIC_POLICIES else range(100)
            for seed in seeds:
                if policy == "bg_mcts":
                    paths = [(b, search.hierarchical(policy, b, seed)) for b in BUDGETS]
                elif policy in ("greedy", "futs"):
                    paths = [(b, seq) for b, seq, _, _ in search.run(policy)]
                else:
                    seq = search.hierarchical(policy, 20, seed)
                    paths = [(b, seq[: b + 1]) for b in BUDGETS]
                for b, seq in paths:
                    result = search.metrics(seq)
                    rows.append(
                        dict(
                            variant=variant,
                            order_id=order_id,
                            first_branch=children[root][0],
                            policy=policy,
                            budget=b,
                            gain=result["gain"],
                            improved=result["improved"],
                            first_improvement_step=result["first"],
                        )
                    )
    combined = summarize(
        pd.concat([archive, pd.DataFrame(rows)], ignore_index=True), keys
    )
    first = combined[combined.variant == "stored"].set_index(["policy", "budget"])
    check = combined[
        (combined.variant == "root") & (combined.order_id == "0")
    ].set_index(["policy", "budget"])
    require((first.gain - check.gain).abs().max() < 1e-9, tid)
    combined["tree_id"] = tid
    combined["region"] = region
    combined.to_csv(WORK / f"orders-{tid}.csv", index=False)
    print("orders", tid, flush=True)


if __name__ == "__main__":
    run_tasks(variants, 2)
