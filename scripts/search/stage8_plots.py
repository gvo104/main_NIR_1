"""Figures for the two series, with the same scale within each comparison."""

from matplotlib import rc_context
from matplotlib.figure import Figure

COLORS = {"development": "#136c89", "new": "#b44b25"}
LABELS = {"development": "Разработка · 9 деревьев", "new": "Вторая серия · 6 деревьев"}
REGIONS = {
    "us": "США",
    "california": "Калифорния",
    "new-york": "Нью-Йорк",
    "florida": "Флорида",
    "illinois": "Иллинойс",
    "texas": "Техас",
}


def save(fig, folder, name):
    fig.savefig(folder / (name + ".svg"), metadata={"Date": None})


def plot(folder, points, comparison, summary):
    with rc_context(
        {"svg.hashsalt": "stage8", "svg.fonttype": "none", "font.family": "DejaVu Sans"}
    ):
        fig = Figure(figsize=(11, 8), layout="constrained")
        axes = fig.subplots(2, 3, sharex=True)
        for i, (metric, reference) in enumerate(
            [("delta", "DFS"), ("greedy_futs", "FUTS")]
        ):
            for ax, budget in zip(axes[i], (5, 10, 20)):
                for group, part in points[points.budget == budget].groupby("series"):
                    ax.scatter(
                        part.prob_delta,
                        part[metric],
                        color=COLORS[group],
                        label=LABELS[group],
                        alpha=0.85,
                    )
                ax.axhline(0, color="#8694a4", lw=0.8)
                ax.set_title(f"Greedy − {reference} · {budget} раскрытий")
                ax.set_ylabel("Разность выигрышей, п. п.")
                if i == 1:
                    ax.set_xlabel("Разность вероятностей, п. п.")
        axes[0, 0].legend(fontsize=8)
        fig.suptitle("Ближайшее улучшение у лучшего и худшего родителей и итог поиска")
        save(fig, folder, "parents")
        base = comparison[
            (comparison.scenario == "original")
            & (comparison.unit == "reveals")
            & (comparison["mode"] == "exact")
        ]
        fig = Figure(figsize=(11, 5), layout="constrained")
        for ax, (group, part) in zip(
            fig.subplots(1, 2, sharey=True), base.groupby("series")
        ):
            for tid, tree in part.groupby("tree_id"):
                hit = tree.hits.iloc[0] > 0
                ax.plot(
                    tree.budget,
                    tree.delta,
                    color="#11796e" if hit else "#bc5036",
                    lw=1.5,
                    marker=".",
                    label=f"{REGIONS[tree.region.iloc[0]]} {tid[-3:]}",
                )
            ax.axhline(0, color="#768899", lw=0.8)
            ax.set_title(LABELS[group])
            ax.set_xticks(range(2, 11))
            ax.set_xlabel("Раскрытия")
            ax.legend(fontsize=8, ncol=2)
            ax.set_ylabel("Greedy − DFS, п. п.")
        fig.suptitle(
            "Преимущество на validation · зелёный — улучшение у корня, красный — его отсутствие"
        )
        save(fig, folder, "budgets")
        fig = Figure(figsize=(11, 7), layout="constrained")
        rows = base[base.budget == 5].sort_values(
            ["series", "hits", "region", "tree_id"], ascending=[True, False, True, True]
        )
        labels = [
            f"{REGIONS[r.region]} {r.tree_id[-3:]} · {'да' if r.hits else 'нет'}"
            for r in rows.itertuples()
        ]
        for ax, field, title in zip(
            fig.subplots(1, 2, sharey=True),
            ["delta", "test_delta"],
            ["Validation 2024/25", "Test 2025/26"],
        ):
            ax.barh(
                labels,
                rows[field],
                color=[
                    "#11796e" if x else "#bc5036"
                    for x in rows["match" if field == "delta" else "test_match"]
                ],
            )
            ax.axvline(0, color="#8694a4", lw=0.8)
            ax.set_title(title)
            ax.set_xlabel("Greedy − DFS, п. п.")
            ax.bar_label(ax.containers[0], fmt="%+.2f", padding=3, fontsize=8)
            ax.margins(x=0.18)
        ax.invert_yaxis()
        fig.suptitle(
            "Пять раскрытий · улучшение у корня · зелёный — признак согласуется с лидером"
        )
        save(fig, folder, "transfer")
        fig = Figure(figsize=(11, 7), layout="constrained")
        view = summary[
            (summary.scenario == "original")
            & (summary.omit == "none")
            & (summary["mode"] == "exact")
        ]
        axes = fig.subplots(2, 2)
        for col, (group, part) in enumerate(view.groupby("series")):
            for i, unit in enumerate(["reveals", "requests"]):
                ax = axes[i, col]
                sample = part[part.unit == unit]
                for field, label, color in [
                    ("signal_loss", "Ошибка признака", "#774b91"),
                    ("probe_loss", "Пробы", "#136c89"),
                    ("branch_loss", "Выбор ветви", "#b44b25"),
                    ("vs_fixed", "Адаптация − F", "#148362"),
                ]:
                    ax.plot(
                        sample.budget,
                        sample[field],
                        label=label,
                        color=color,
                        marker="o",
                        ms=3,
                    )
                ax.axhline(0, color="#8694a4", lw=0.8)
                ax.set_xticks(sample.budget)
                ax.set_xlabel("Раскрытия" if i == 0 else "Лимит запросов")
                ax.set_ylabel("Разность, п. п.")
                ax.set_title(LABELS[group])
        axes[0, 0].legend(fontsize=8, ncol=2)
        fig.suptitle("Цена адаптации на validation · F — лучшая единая политика")
        save(fig, folder, "adaptation")
