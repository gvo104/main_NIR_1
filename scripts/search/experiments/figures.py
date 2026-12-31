"""Reproducible plots for the four additional experiments."""

from matplotlib import rc_context
from matplotlib.figure import Figure
from stage8_plots import REGIONS, LABELS

TEAL = "#10796d"
ORANGE = "#bc502d"
BLUE = "#225d97"


def save(fig, folder, name):
    fig.savefig(folder / (name + ".svg"), metadata={"Date": None})


def plot(folder, results):
    with rc_context(
        {
            "svg.hashsalt": "stage8experiments",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
        }
    ):
        controls = results["control_trees"].sort_values(["series", "region", "tree_id"])
        fig = Figure(figsize=(11, 6.6), layout="constrained")
        axes = fig.subplots(1, 2, sharey=True, sharex=True)
        for ax, kind, title in zip(
            axes, ["level", "packet"], ["Отдельные оценки", "Пары оценок детей"]
        ):
            part = controls[controls.control == kind]
            labels = [
                f"{REGIONS[r.region]} {r.tree_id[-3:]}" for r in part.itertuples()
            ]
            ax.hlines(labels, part.p05, part.p95, color="#a4bdcd", lw=5, label="5–95%")
            ax.scatter(part.p50, labels, s=30, color=BLUE, label="Медиана")
            ax.scatter(
                part.original,
                labels,
                s=32,
                color=ORANGE,
                marker="D",
                label="Исходное дерево",
            )
            ax.axvline(0, color="#8295a1", lw=0.8)
            ax.set_xlabel("Greedy − DFS, п. п.")
            ax.set_title(title)
            ax.legend(fontsize=8, loc="lower right")
        axes[0].invert_yaxis()
        fig.suptitle("Пять раскрытий · исходная разность и 200 перемешиваний на дерево")
        save(fig, folder, "controls")

        shapes = results["shape_trees"]
        shapes = shapes[shapes["mode"] != "stored"]
        fig = Figure(figsize=(11, 5), layout="constrained")
        axes = fig.subplots(1, 2, sharey=True)
        names = {
            "original": "Исходная",
            "depth3": "Глубина 3",
            "depth4": "Глубина 4",
            "root2": "Два ребёнка корня",
            "width1": "Одно продолжение",
        }
        for ax, (series, part) in zip(axes, shapes.groupby("series")):
            for form, line in part.groupby("form"):
                means = line.groupby("budget").delta.mean()
                ax.plot(means.index, means, marker="o", label=names[form])
            ax.axhline(0, color="#8295a1", lw=0.8)
            ax.set_title(LABELS[series])
            ax.set_xticks([5, 10, 20])
            ax.set_xlabel("Раскрытия")
            ax.set_ylabel("Greedy − DFS, п. п.")
            ax.legend(fontsize=8)
        fig.suptitle("Влияние формы дерева на результат поиска")
        save(fig, folder, "shapes")

        probes = results["probe_summary"]
        fig = Figure(figsize=(11, 6), layout="constrained")
        axes = fig.subplots(2, 2)
        for col, (series, part) in enumerate(probes.groupby("series")):
            for row, (unit, budget) in enumerate([("reveals", 5), ("requests", 10)]):
                ax = axes[row, col]
                view = part[(part.unit == unit) & (part.budget == budget)].set_index(
                    "policy"
                )
                for name, label, color in [
                    ("first", "Первая ветвь", BLUE),
                    ("best", "Лучшая по MAE", ORANGE),
                ]:
                    choices = view.loc[[name + str(k) for k in (1, 2, 3)]]
                    ax.plot(
                        [1, 2, 3], choices.gain, marker="o", color=color, label=label
                    )
                    for k, r in enumerate(choices.itertuples(), 1):
                        if k > 1 or name == "best":
                            ax.annotate(
                                f"{r.requests:.1f}",
                                (k, r.gain),
                                xytext=(0, 8 if name == "first" else -14),
                                textcoords="offset points",
                                ha="center",
                                fontsize=8,
                                color=color,
                            )
                ax.axhline(
                    view.loc["greedy", "fixed"],
                    color=TEAL,
                    ls="--",
                    label="Лучшая единая политика",
                )
                ax.set_title(
                    LABELS[series]
                    + " · "
                    + ("5 раскрытий" if row == 0 else "10 запросов")
                )
                ax.set_xticks([1, 2, 3])
                ax.set_xlabel("Лимит проб")
                ax.set_ylabel("Снижение MAE, %")
                ax.margins(x=0.12, y=0.22)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(
            "Стартовые пробы · подписи у точек показывают среднее число запросов"
        )
        save(fig, folder, "probes")

        weeks = results["weekly_series"]
        fig = Figure(figsize=(11, 6), layout="constrained")
        axes = fig.subplots(2, 1, sharex=True)
        for ax, (series, part) in zip(
            axes, weeks[weeks.period == "test"].groupby("series")
        ):
            for rival, color in [
                ("greedy", BLUE),
                ("dfs", TEAL),
                ("best_branch", ORANGE),
            ]:
                line = part[part.rival == rival]
                ax.plot(
                    line.week,
                    line.contribution.cumsum(),
                    label="early − " + rival,
                    color=color,
                )
            ax.axhline(0, color="#8295a1", lw=0.8)
            ax.axvspan(1, 7, color="#cddbe7", alpha=0.4)
            ax.set_title(LABELS[series])
            ax.set_ylabel("Накопленный вклад, п. п.")
            ax.legend(fontsize=8)
        axes[-1].set_xlabel("Неделя test 2025/26")
        fig.suptitle(
            "Пять раскрытий · накопленная разность выигрышей относительно persistence"
        )
        save(fig, folder, "transfer")
