"""Export validation forecasts for the selected nodes and search curves."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from matplotlib import dates as mdates
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter

from nir_stage1.manual_ridge import forecast_manual_ridge
from nir_stage1.prepare import DATA_PATH, load_verified_dataset
from nir_stage1.evaluate import evaluate_validation
from nir_stage2.plot_forecasts import REGION_NAMES, _candidate_forecast, _mae
from nir_stage2.tree import read_json, sha256_file

from series import BUDGETS, LABELS, LOCATIONS, OUTPUT, ROOT, input_file, inputs, require

COLORS = dict(
    zip(
        LABELS,
        ("#925b35", "#c3343b", "#cb58a4", "#26813c", "#8850ac", "#00899f", "#d77908"),
        strict=True,
    )
)


def load_forecast(tree, chosen):
    task = read_json(tree / "tree.json")["task"]
    loc = task["location"]
    data = DATA_PATH if loc == "US" else DATA_PATH.parent / loc / DATA_PATH.name
    require(sha256_file(data) == task["dataset_sha256"], f"{tree}: dataset mismatch")
    dataset = load_verified_dataset(data)
    folds = dataset.folds("validation")
    truth = [f.truth for f in folds]
    baseline = [f.history[-1][1] for f in folds]
    ridge = [forecast_manual_ridge(f) for f in folds]
    values = {"truth": truth, "baseline": baseline, "manual_ridge": ridge}
    cache = {"n000": baseline}
    for row in chosen:
        node = row["node_id"]
        if node not in cache:
            cache[node], _ = _candidate_forecast(
                tree,
                node,
                dataset,
                folds,
                evaluator=evaluate_validation,
                report_dir=ROOT / "artifacts/stage2/runs" / tree.name,
            )
        forecast = cache[node]
        require(
            abs(_mae(forecast, truth) - float(row["validation_mae"])) < 1e-8,
            f"{tree}/{node}: inconsistent MAE",
        )
        values[row["policy"]] = forecast
    require(
        len(folds) == 35
        and set(values) == {"truth", "baseline", "manual_ridge", *LABELS},
        f"{tree}: incomplete predictions",
    )
    return folds, values


def draw(ax, folds, values, chosen, short=False):
    dates = [f.target_end_date for f in folds]
    truth = values["truth"]
    ax.plot(dates, truth, color="#162235", lw=2.4, label="Факт", zorder=4)
    groups = defaultdict(list)
    for row in chosen:
        groups[tuple(values[row["policy"]])].append(row)
    for key, label, color, style in (
        ("baseline", "Persistence", "#68788a", "--"),
        ("manual_ridge", "Ручная Ridge", "#235fa2", "-."),
    ):
        points = values[key]
        matching = groups.pop(tuple(points), [])
        names = [LABELS[r["policy"]] for r in matching]
        if names:
            label += " · " + ", ".join(names)
        ax.plot(
            dates,
            points,
            color=color,
            lw=1.8,
            ls=style,
            label=f"{label} · MAE {_mae(points,truth):.2f}",
        )
    for points, group in groups.items():
        labels = []
        for row in group:
            title = LABELS[row["policy"]]
            if not short:
                title += f" {row['node_id']}"
                if int(row["total_runs"]) > 1:
                    title += f" ({row['selected_runs']}/{row['total_runs']})"
            labels.append(title)
        label = " / ".join(labels) + f" · MAE {_mae(points,truth):.2f}"
        ax.plot(dates, points, color=COLORS[group[0]["policy"]], lw=1.8, label=label)
    ax.set_ylabel("Госпитализации")
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonthday=15))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m.%Y"))
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", " "))
    )
    ax.grid(axis="y", color="#e2e8f0")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if short:
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, fontsize=8)
    else:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.13),
            frameon=False,
            ncol=2,
            fontsize=9,
        )


def save(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=170, bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def export_forecasts(output, budget):
    selected = defaultdict(list)
    with (OUTPUT / "selected_nodes.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            if int(row["budget"]) == budget:
                selected[row["tree_id"]].append(row)
    require(len(selected) == 9, "Expected nine trees")
    for region in LOCATIONS.values():
        members = sorted(
            [tid for tid, rows in selected.items() if rows[0]["region"] == region],
            key=lambda name: name[-3:],
        )
        require(len(members) == 3, f"{region}: missing trees")
        name = REGION_NAMES[next(k for k, v in LOCATIONS.items() if v == region)]
        panel, axes = plt.subplots(
            3, 1, figsize=(15, 12), sharex=True, sharey=True, layout="constrained"
        )
        title = f"{name} · Validation 2024/25 · бюджет {budget} · сохранённый порядок"
        panel.suptitle(title, fontsize=16, fontweight="bold")
        for ax, tid in zip(axes, members, strict=True):
            rows = selected[tid]
            tree = ROOT / "data/stage2/trees" / tid
            folds, values = load_forecast(tree, rows)
            stem = output / f"{region}-{tid[-3:]}"
            with stem.with_suffix(".csv").open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(("issue_date", "target_end_date", *values))
                for fold, week in zip(
                    folds, zip(*values.values(), strict=True), strict=True
                ):
                    writer.writerow((fold.issue_date, fold.target_end_date, *week))
            fig, single = plt.subplots(figsize=(13, 7.5), layout="constrained")
            fig.suptitle(
                f"{name} · прогнозы выбранных узлов · дерево {tid[-3:]}",
                fontsize=16,
                fontweight="bold",
            )
            single.set_title(
                f"Validation 2024/25 · бюджет {budget} · сохранённый порядок · наиболее частый узел по 1000 seeds",
                fontsize=10,
            )
            draw(single, folds, values, rows)
            save(fig, stem)
            draw(ax, folds, values, rows, short=True)
            ax.set_title(
                f"Дерево {tid[-3:]} · {read_json(tree/'tree.json')['generator']['provider']}",
                loc="left",
                fontsize=11,
            )
        save(panel, output / region)


def export_curves(output):
    curves = defaultdict(list)
    for name, config, orders in inputs():
        if orders:
            continue
        with input_file(name, "trajectories.jsonl") as file:
            for line in file:
                run = json.loads(line)
                for event in run["events"]:
                    curves[
                        run["tree_id"],
                        run["policy"],
                        run.get("planned_budget", 20),
                        event["step"],
                    ].append(event["best_mae"])
    with (output / "curves.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ("tree_id", "policy", "planned_budget", "step", "mean_best_mae", "runs")
        )
        for key, values in sorted(curves.items()):
            writer.writerow((*key, mean(values), len(values)))
    for tid in sorted({key[0] for key in curves}):
        region = LOCATIONS[
            read_json(ROOT / "data/stage2/trees" / tid / "tree.json")["task"][
                "location"
            ]
        ]
        fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
        for policy, label in LABELS.items():
            for budget in (BUDGETS if policy == "bg_mcts" else (20,)):
                steps = range(budget + 1)
                scores = [mean(curves[tid, policy, budget, s]) for s in steps]
                ax.plot(
                    steps,
                    scores,
                    label=label + (f" · {budget}" if policy == "bg_mcts" else ""),
                    color=COLORS[policy],
                    ls={5: ":", 10: "--", 20: "-"}[budget],
                )
        ax.set(
            title=f"{region} · {tid[-3:]} · сохранённый порядок",
            xlabel="Число раскрытий",
            ylabel="Средний лучший validation MAE",
        )
        ax.grid(alpha=0.25)
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
        fig.savefig(output / f"{region}-{tid[-3:]}-curve.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=BUDGETS, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or OUTPUT / f"budget-{args.budget}"
    output.mkdir(parents=True, exist_ok=True)
    export_forecasts(output, args.budget)
    if args.budget == 20:
        export_curves(output)


if __name__ == "__main__":
    main()
