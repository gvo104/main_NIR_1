"""Plot mean best-so-far MAE from a saved comparison's trajectories."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectories", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    values = defaultdict(list)
    with args.trajectories.open(encoding="utf-8") as file:
        for line in file:
            run = json.loads(line)
            policy = run["policy"]
            if "planned_budget" in run:
                policy = f"{policy} (budget {run['planned_budget']})"
            for event in run["events"]:
                values[(run["tree_id"], policy, event["step"])].append(
                    event["best_mae"]
                )
    tree_ids = {key[0] for key in values}
    if len(tree_ids) != 1:
        raise ValueError("plot one tree at a time")
    tree_id = tree_ids.pop()
    args.output.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 4.5))
    with (args.output / "curves.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("tree_id", "policy", "step", "mean_best_mae", "runs"))
        for policy in sorted({key[1] for key in values}):
            steps = sorted(key[2] for key in values if key[1] == policy)
            scores = [mean(values[(tree_id, policy, step)]) for step in steps]
            for step, score in zip(steps, scores, strict=True):
                writer.writerow(
                    (tree_id, policy, step, score, len(values[(tree_id, policy, step)]))
                )
            axis.plot(steps, scores, label=policy)
    axis.set(
        xlabel="Раскрытые кандидаты", ylabel="Лучший validation MAE", title=tree_id
    )
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(args.output / "curves.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    main()
