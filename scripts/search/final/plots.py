"""Paired results, with the two tree series shown separately."""

from matplotlib import rc_context
from matplotlib.figure import Figure
import numpy as np
from archive import BUDGETS, POLICIES, read
from decision import ACTIONS
from stage8_plots import LABELS, REGIONS, save

NAMES = ["Greedy", "DFS", "FUTS", "early", "best_branch"]
ACTIONS_RU = [
    "Greedy",
    "В глубину",
    "Тот же родитель",
    "Вторая ветвь",
    "Случайная другая",
]
BLUE, ORANGE, TEAL = "#205f96", "#b94429", "#087766"


def panels(title, ylabel, labels=NAMES):
    fig = Figure(figsize=(12, 5.5), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, series in zip(axes, LABELS):
        ax.set_title(
            LABELS[series]
            if labels == NAMES
            else LABELS[series].split(" ·")[0] + " · 4 дерева"
        )
        ax.set_xticks(range(len(labels)), labels, rotation=16, ha="right")
        ax.axhline(0, color="#909da5", lw=0.8)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(ylabel)
    fig.suptitle(title)
    return fig, axes


def pair_chart(folder, table, decision):
    fig = Figure(figsize=(11, 6), layout="constrained")
    axes = fig.subplots(1, 2, sharex=True)
    for ax, series in zip(axes, LABELS):
        part = table[table.series == series].sort_values(["region", "tree_id"])
        labels = [REGIONS[r.region] + " " + r.tree_id[-3:] for r in part.itertuples()]
        ax.axvline(0, color="#909da5", lw=1)
        if decision:
            ax.barh(
                labels,
                part.delta,
                color=[TEAL if x > 0 else ORANGE for x in part.delta],
            )
            ax.set_xlabel("Вторая ветвь − углубление, п. п.")
        else:
            ax.scatter(part.search, labels, color=BLUE, label="Поиск", marker="s")
            ax.scatter(part.selection, labels, color=ORANGE, label="Выбор", marker="o")
            ax.scatter(part.total, labels, color="black", label="Сумма", marker="x")
            ax.set_xlabel("Разность потерь, п. п.")
            ax.legend(
                loc="lower center", bbox_to_anchor=(0.5, -0.27), ncol=3, fontsize=9
            )
        ax.set_title(LABELS[series].split(" ·")[0])
        ax.invert_yaxis()
    fig.suptitle(
        "Выигрыш на validation после смены действия · 5 раскрытий"
        if decision
        else "Потери best_branch относительно DFS · 5 раскрытий · test"
    )
    save(fig, folder, "decision_delta" if decision else "paired")


def plot(folder, trees, changes, paired):
    with rc_context(
        {
            "svg.hashsalt": "stage8final",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
        }
    ):
        main = trees.query("mode=='shuffled' and period=='test'")
        fig = Figure(figsize=(12, 8), layout="constrained")
        axes = fig.subplots(2, 3, sharey=True)
        for group, row in zip(LABELS, axes):
            for ax, budget in zip(row, BUDGETS):
                table = (
                    main[(main.series == group) & (main.budget == budget)]
                    .groupby("policy")[["search", "selection"]]
                    .mean()
                    .loc[list(POLICIES)]
                )
                ax.bar(NAMES, table.search, label="Поиск", color=BLUE)
                ax.bar(
                    NAMES,
                    table.selection,
                    bottom=table.search,
                    label="Выбор",
                    color=ORANGE,
                )
                ax.tick_params(axis="x", labelrotation=30)
                ax.set_title(f"{LABELS[group].split(' ·')[0]} · {budget} раскрытий")
            row[0].set_ylabel("Потери, п. п.")
        axes[0, 0].legend()
        fig.suptitle("Разрыв до минимума test MAE дерева · 200 порядков")
        save(fig, folder, "losses")

        fig, axes = panels(
            "Изменение потерь при росте бюджета · test", "Изменение, п. п."
        )
        x = np.arange(len(NAMES))
        for ax, series in zip(axes, LABELS):
            sample = changes.query(
                "mode=='shuffled' and period=='test' and series==@series"
            )
            for j, (budget, label) in enumerate([(10, "5 → 10"), (20, "10 → 20")]):
                change = (
                    sample[sample.budget == budget]
                    .groupby("policy")[["search", "selection"]]
                    .mean()
                    .loc[list(POLICIES)]
                )
                for k, (field, title, color) in enumerate(
                    [("search", "Поиск", BLUE), ("selection", "Выбор", ORANGE)]
                ):
                    ax.bar(
                        x + (2 * j + k - 1.5) * 0.2,
                        change[field],
                        width=0.19,
                        label=f"{title} · {label}",
                        alpha=1 if j == 0 else 0.55,
                        color=color,
                    )
        axes[0].legend(fontsize=8, ncol=2)
        save(fig, folder, "changes")

        fig = Figure(figsize=(11, 5.3), layout="constrained")
        axes = fig.subplots(1, 2, sharey=True, sharex=True)
        for ax, series in zip(axes, LABELS):
            part = main[main.series == series]
            for i, policy in enumerate(POLICIES):
                data = (
                    part[part.policy == policy]
                    .groupby("budget")[["best_seen", "gain"]]
                    .mean()
                )
                ax.plot(
                    data.best_seen,
                    data.gain,
                    marker="o",
                    markevery=[0, 1],
                    label=NAMES[i],
                )
                ax.scatter(
                    data.best_seen.iloc[-1],
                    data.gain.iloc[-1],
                    marker=">",
                    zorder=3,
                    color=ax.lines[-1].get_color(),
                )
            ax.axhline(0, color="#909da5", lw=0.8)
            ax.set_xlabel("Лучшая раскрытая программа, %")
            ax.set_title(LABELS[series])
        axes[0].set_ylabel("Выбранная по validation программа, %")
        axes[0].legend(fontsize=8)
        fig.suptitle(
            "Снижение test MAE относительно persistence · 5 → 10 → 20 раскрытий"
        )
        save(fig, folder, "discovery")
        pair_chart(
            folder,
            paired.query(
                "period=='test' and mode=='shuffled' and policy=='best_branch' and rival=='dfs' and budget==5"
            ),
            False,
        )

        decisions = read(folder / "decision_trees.csv")
        fig, axes = panels(
            "Действие на пятом шаге при H = 0", "Снижение validation MAE, %", ACTIONS_RU
        )
        for ax, series in zip(axes, LABELS):
            for j, budget in enumerate(BUDGETS):
                part = decisions.query(
                    "series==@series and budget==@budget and mode!='stored'"
                )
                ax.bar(
                    x + (j - 1) * 0.25,
                    part[list(ACTIONS)].mean(),
                    width=0.24,
                    label=f"{budget} раскрытий",
                    color=[BLUE, TEAL, ORANGE][j],
                )
        axes[1].legend(fontsize=9, loc="upper right")
        save(fig, folder, "decision")
        pair_chart(folder, decisions[decisions.budget == 5], True)
