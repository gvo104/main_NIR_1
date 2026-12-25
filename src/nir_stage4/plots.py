"""Comparison of the fixed validation choices across seasons."""

import csv
from collections import defaultdict
from datetime import date

from matplotlib import dates as mdates
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter

from .held_out import BUDGETS, REGIONS, SERIES, choices, require

LABELS = {
    "random": "Random",
    "greedy": "Greedy",
    "epsilon_greedy": "ε-greedy",
    "futs": "FUTS",
    "exts": "ExTS",
    "ab_mcts": "AB-MCTS-A",
    "bg_mcts": "BG-MCTS",
}
COLORS = dict(
    zip(
        LABELS,
        ("#925b35", "#c3343b", "#cb58a4", "#26813c", "#8850ac", "#00899f", "#d77908"),
        strict=True,
    )
)
NAMES = {"us": "США", "california": "Калифорния", "new-york": "Нью-Йорк"}


def save(fig, path):
    with plt.rc_context({"svg.hashsalt": "nir-held-out-2025-26"}):
        fig.savefig(path, metadata={"Date": None}, bbox_inches="tight")
    plt.close(fig)


def comparison(output, regional, overall):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained", sharex=True)
    for ax, region in zip(axes.flat, (*REGIONS, None), strict=True):
        rows = [r for r in regional if r["region"] == region] if region else overall
        by_key = {(r["policy"], r["budget"]): r for r in rows}
        for policy, label in LABELS.items():
            for field, style in (
                ("validation_improvement_pct", "--"),
                ("test_improvement_pct", "-"),
            ):
                values = [by_key[policy, b][field] for b in BUDGETS]
                ax.plot(
                    BUDGETS,
                    values,
                    color=COLORS[policy],
                    ls=style,
                    lw=1.8,
                    marker="o" if style == "-" else None,
                    label=label if style == "-" else None,
                )
        ax.set_title(
            NAMES.get(region, "Все девять деревьев"), loc="left", fontweight="bold"
        )
        ax.set_xticks(BUDGETS)
        ax.axhline(0, color="#8090a0", lw=0.8)
        ax.grid(axis="y", alpha=0.25)
        ax.set_xlabel("Бюджет раскрытий")
        ax.set_ylabel("Улучшение относительно persistence, %")
    fig.suptitle(
        "Качество выбранных программ · validation 2024/25 (пунктир) и test 2025/26 (сплошная линия)",
        fontsize=14,
        fontweight="bold",
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=7, frameon=False)
    save(fig, output / "validation-test.svg")


def forecast_panels(output, weeks, refs):
    trajectories = defaultdict(list)
    for w in weeks:
        trajectories[w["region"], w["program_sha256"]].append(w)
    lookup = {(r["tree_id"], r["node_id"]): r["program_sha256"] for r in choices()}
    selected = defaultdict(list)
    with (SERIES / "selected_nodes.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["budget"] == "20":
                selected[row["tree_id"]].append(row)
    for region in REGIONS:
        truth = [r for r in refs if r["region"] == region]
        dates = [date.fromisoformat(r["target_end_date"]) for r in truth]
        members = sorted(
            (tid for tid, rows in selected.items() if rows[0]["region"] == region),
            key=lambda x: x[-3:],
        )
        require(
            len(members) == 3 and len(truth) == 35,
            f"Incomplete forecast panel: {region}",
        )
        fig, axes = plt.subplots(
            3, 1, figsize=(16, 12), sharex=True, sharey=True, layout="constrained"
        )
        fig.suptitle(
            f"{NAMES[region]} · test 2025/26 · бюджет 20 · узлы, выбранные на validation",
            fontsize=16,
            fontweight="bold",
        )
        for ax, tid in zip(axes, members, strict=True):
            ax.set_title(f"Дерево {tid[-3:]}", loc="left")
            ax.plot(
                dates,
                [r["truth"] for r in truth],
                color="#162235",
                label="Факт",
                lw=2.4,
                zorder=4,
            )
            groups = defaultdict(list)
            errors = []
            for row in selected[tid]:
                node = row["node_id"]
                series = trajectories[region, lookup[tid, node]]
                require(
                    [w["target_end_date"] for w in series]
                    == [r["target_end_date"] for r in truth],
                    f"Inconsistent dates: {tid}/{node}",
                )
                if any(w["status"] != "PASS" for w in series):
                    errors.append(f"{LABELS[row['policy']]} {node}")
                    continue
                groups[tuple(w["prediction"] for w in series)].append(row)
            for key, label, color, style in (
                ("persistence", "Persistence", "#68788a", "--"),
                ("manual_ridge", "Ручная Ridge", "#235fa2", "-."),
            ):
                points = tuple(r[key] for r in truth)
                names = [LABELS[r["policy"]] for r in groups.pop(points, [])]
                if names:
                    label += " · " + ", ".join(names)
                ax.plot(dates, points, color=color, ls=style, label=label, lw=1.8)
            for points, group in groups.items():
                label = " / ".join(
                    f"{LABELS[r['policy']]} {r['node_id']}" for r in group
                )
                ax.plot(
                    dates, points, color=COLORS[group[0]["policy"]], label=label, lw=1.8
                )
            if errors:
                ax.set_title(
                    "Неполная оценка: " + ", ".join(errors), loc="right", fontsize=9
                )
            ax.set_ylim(bottom=0)
            ax.set_ylabel("Госпитализации")
            ax.xaxis.set_major_locator(mdates.MonthLocator(bymonthday=15))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%m.%Y"))
            ax.yaxis.set_major_formatter(
                FuncFormatter(lambda n, _: f"{n:,.0f}".replace(",", " "))
            )
            ax.grid(axis="y", alpha=0.25)
            ax.legend(
                loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, fontsize=9
            )
        save(fig, output / f"forecasts-{region}.svg")


def export_plots(output, regional, overall, weeks, refs):
    comparison(output, regional, overall)
    forecast_panels(output, weeks, refs)
