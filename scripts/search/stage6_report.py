"""Assemble stage 6 tables from the frozen choices and verified weekly forecasts."""

from itertools import combinations
from pathlib import Path
import math
import pandas as pd
import numpy as np
from stage6 import (
    WORK,
    REPORT,
    HELD_OUT,
    SERIES,
    KEY,
    GROUP,
    POLICY_NAMES,
    stage4,
    checked,
    read_json,
    require,
    sha256_file,
    atomic_write_json,
    ROOT,
)


def forecasts(manifest):
    for name, digest in read_json(HELD_OUT / "manifest.json")["outputs"].items():
        require(sha256_file(HELD_OUT / name) == digest, name)
    ref = pd.read_csv(HELD_OUT / "references.csv", float_precision="round_trip")
    weeks = pd.read_csv(HELD_OUT / "weeks.csv.gz", float_precision="round_trip")
    records = []
    calendar = stage4.datasets()
    for item in manifest["queue"]:
        region = item["region"]
        folder = stage4.program_dir(WORK, item)
        report = read_json(folder / "report.json")
        require(
            report["program_sha256"] == item["program_sha256"]
            and report["split"] == "test"
            and report["location"] == stage4.REGIONS[region],
            "report identity",
        )
        errors = []
        for fold, row in zip(
            calendar[region].folds("test"), report["folds"], strict=True
        ):
            date = fold.target_end_date.isoformat()
            require(read_json(folder / "weeks" / f"{date}.json") == row, date)
            require(
                all(
                    row[key] == getattr(fold, key).isoformat()
                    for key in [
                        "target_end_date",
                        "as_of",
                        "reference_date",
                        "issue_date",
                    ]
                ),
                date,
            )
            if row["status"] == "PASS":
                require(
                    math.isfinite(row["prediction"])
                    and row["prediction"] >= 0
                    and row["absolute_error"] == abs(row["prediction"] - fold.truth),
                    date,
                )
                errors.append(row["absolute_error"])
            else:
                require(
                    row["status"] == "ERROR"
                    and row["prediction"] is None
                    and row["absolute_error"] is None,
                    date,
                )
            records.append({**item, "error_type": None, **row})
        require(
            report["mae"] == (math.fsum(errors) / 35 if len(errors) == 35 else None),
            "program MAE",
        )
    extra = pd.DataFrame(records)[weeks.columns]
    all_weeks = pd.concat([weeks, extra], ignore_index=True)
    require(
        len(extra) == 35 * len(manifest["queue"])
        and len(all_weeks) == 7000 + len(extra),
        "week coverage",
    )
    require(not all_weeks.duplicated(KEY + ["target_end_date"]).any(), "duplicate week")
    joined = all_weeks.merge(
        ref, on=["region", "target_end_date", "issue_date", "as_of"], validate="m:1"
    )
    require(len(joined) == len(all_weeks), "missing reference")
    np.testing.assert_allclose(
        (joined.prediction - joined.truth).abs(), joined.absolute_error, rtol=0, atol=0
    )
    groups = joined.groupby(KEY).absolute_error
    models = groups.agg(weeks="size", successful="count", test_mae="mean").reset_index()
    require(models.weeks.eq(35).all(), "incomplete weeks")
    models.loc[models.successful != 35, "test_mae"] = np.nan
    models["status"] = np.where(models.successful == 35, "PASS", "ERROR")
    old = pd.read_csv(HELD_OUT / "programs.csv").merge(
        models, on=KEY, suffixes=("_old", "")
    )
    require(len(old) == 200, "missing stage 4 scores")
    np.testing.assert_allclose(old.test_mae, old.test_mae_old, rtol=0, atol=1e-9)
    ref["persistence_mae"] = (ref.truth - ref.persistence).abs()
    ref["ridge_mae"] = (ref.truth - ref.manual_ridge).abs()
    baseline = ref.groupby("region")[["persistence_mae", "ridge_mae"]].mean()
    return models, extra, joined, baseline


def tables(manifest):
    models, extra, weeks, baseline = forecasts(manifest)
    choices = pd.read_csv(
        WORK / "choices.csv.gz", keep_default_na=False, float_precision="round_trip"
    )
    choices = choices.merge(models, on=KEY, how="left", validate="m:1").join(
        baseline, on="region"
    )
    require(choices.status.notna().all(), "missing result")
    require(len(choices) == 2187081, "choice count")
    models["choices"] = (
        choices.groupby(KEY)
        .size()
        .reindex(pd.MultiIndex.from_frame(models[KEY]), fill_value=0)
        .values
    )
    choices["success"] = choices.status.eq("PASS")
    choices["fallback"] = choices.test_mae.fillna(choices.persistence_mae)
    choices["test_gain"] = 100 * (1 - choices.test_mae / choices.persistence_mae)
    choices["fallback_gain"] = 100 * (1 - choices.fallback / choices.persistence_mae)
    choices["ridge_gain"] = 100 * (1 - choices.ridge_mae / choices.persistence_mae)
    choices["beats_ridge"] = choices.fallback < choices.ridge_mae
    choices["beats_persistence"] = choices.fallback < choices.persistence_mae
    val = (
        pd.read_csv(SERIES / "tree_summary.csv")
        .drop_duplicates("tree_id")
        .set_index("tree_id")
        .baseline
    )
    choices["validation_gain"] = 100 * (1 - choices.best_mae / choices.tree_id.map(val))
    keys = GROUP + ["mode", "order_id"]
    metrics = [
        "best_mae",
        "validation_gain",
        "test_mae",
        "test_gain",
        "fallback",
        "fallback_gain",
        "success",
        "ridge_gain",
        "beats_ridge",
        "beats_persistence",
    ]
    orders = choices.groupby(keys)[metrics].mean().reset_index()
    require(len(orders) == 9 * 201 * 21, "missing groups")
    trees = orders.groupby(GROUP + ["mode"])[metrics].mean().reset_index()
    shuffled = orders[orders["mode"] == "shuffled"]
    stored = orders[orders["mode"] == "stored"].set_index(GROUP)
    spread = shuffled.groupby(GROUP).fallback_gain.agg(["min", "median", "max", "std"])
    spread["stored"] = stored.fallback_gain
    spread["percentile"] = shuffled.groupby(GROUP).apply(
        lambda x: (x.fallback_gain <= stored.loc[x.name, "fallback_gain"]).mean()
    )
    spread["mean"] = shuffled.groupby(GROUP).fallback_gain.mean()
    overall = (
        trees.groupby(["mode", "policy", "budget"])[
            [
                "validation_gain",
                "test_gain",
                "fallback_gain",
                "success",
                "ridge_gain",
                "beats_ridge",
                "beats_persistence",
            ]
        ]
        .mean()
        .reset_index()
    )
    regional = (
        trees.groupby(["region", "mode", "policy", "budget"])[metrics]
        .mean()
        .reset_index()
    )
    pairs = []
    for mode, subset in orders.groupby("mode"):
        pivot = subset.pivot(
            index=["region", "tree_id", "budget", "order_id"],
            columns="policy",
            values="fallback_gain",
        )
        for a, b in combinations(POLICY_NAMES, 2):
            diff = pivot[a] - pivot[b]
            per_tree = diff.groupby(level=[0, 1, 2]).mean()
            for budget in (5, 10, 20):
                comparisons = diff.xs(budget, level="budget")
                scores = per_tree.xs(budget, level="budget")
                regional_scores = scores.groupby(level="region").mean()
                margin = scores.mean()
                leave_tree = (scores.sum() - scores) / 8
                leave_region = (regional_scores.sum() - regional_scores) / 2
                pairs.append(
                    dict(
                        mode=mode,
                        budget=budget,
                        left=a,
                        right=b,
                        mean=margin,
                        median=scores.median(),
                        minimum=scores.min(),
                        maximum=scores.max(),
                        wins=sum(scores > 1e-9),
                        ties=sum(abs(scores) <= 1e-9),
                        losses=sum(scores < -1e-9),
                        order_win_rate=(comparisons > 1e-9).mean(),
                        order_tie_rate=(abs(comparisons) <= 1e-9).mean(),
                        exclude_tree_min=leave_tree.min(),
                        exclude_tree_max=leave_tree.max(),
                        exclude_region_min=leave_region.min(),
                        exclude_region_max=leave_region.max(),
                        **{t: score for (_, t), score in scores.items()},
                    )
                )
    comparison = choices[choices.budget.isin([10, 20])]
    idx = ["region", "tree_id", "policy", "mode", "order_id", "seed"]
    cols = [
        "best_node_id",
        "program_sha256",
        "test_mae",
        "fallback_gain",
        "validation_gain",
        "success",
    ]
    ten, twenty = [
        comparison[comparison.budget == b].set_index(idx)[cols] for b in (10, 20)
    ]
    require(ten.index.equals(twenty.index), "trajectory pairing")
    joined = ten.join(
        twenty, lsuffix="_10", rsuffix="_20", validate="1:1"
    ).reset_index()
    joined["change"] = joined.best_node_id_10 != joined.best_node_id_20
    joined["test_delta"] = joined.fallback_gain_20 - joined.fallback_gain_10
    joined["val_delta"] = joined.validation_gain_20 - joined.validation_gain_10
    joined["improved"] = joined.test_delta > 1e-9
    joined["worse"] = joined.test_delta < -1e-9
    joined["both_success"] = joined.success_10 & joined.success_20
    joined["actual_delta"] = joined.test_mae_10 - joined.test_mae_20
    transitions = (
        joined.groupby(["region", "tree_id", "mode", "policy"])
        .agg(
            choices=("change", "size"),
            changed=("change", "sum"),
            improved=("improved", "sum"),
            worse=("worse", "sum"),
            both_success=("both_success", "sum"),
            test_delta=("test_delta", "mean"),
            val_delta=("val_delta", "mean"),
            actual_mae_delta=("actual_delta", "mean"),
        )
        .reset_index()
    )
    transitions["change_rate"] = transitions.changed / transitions.choices
    transitions["improved_if_changed"] = transitions.improved / transitions.changed
    transitions["worse_if_changed"] = transitions.worse / transitions.changed
    transitions["tie_if_changed"] = (
        1 - transitions.improved_if_changed - transitions.worse_if_changed
    )
    return dict(
        programs=models,
        extra_weeks=extra,
        tree_results=trees,
        regional=regional,
        overall=overall,
        spread=spread.reset_index(),
        paired=pd.DataFrame(pairs),
        transitions=transitions,
        weekly_contributions=weekly_contributions(joined, weeks, baseline),
    )


def weekly_contributions(joined, weeks, baseline):
    rows = []
    values = weeks.pivot(index=KEY, columns="target_end_date", values="absolute_error")
    truth = weeks.drop_duplicates(["region", "target_end_date"]).sort_values(
        "target_end_date"
    )
    for (region, tid, mode, policy), group in joined.groupby(
        ["region", "tree_id", "mode", "policy"]
    ):
        regional = truth[truth.region == region]
        peak = regional.truth.to_numpy().argmax()
        lag = regional.lag_days.to_numpy()
        delta = np.zeros(35)
        for b, sign in ((10, 1), (20, -1)):
            for digest, count in group[f"program_sha256_{b}"].value_counts().items():
                error = values.loc[region, digest].to_numpy()
                if np.isnan(error).any():
                    error = (regional.truth - regional.persistence).abs().to_numpy()
                delta += sign * count * error
        delta *= 100 / (len(group) * 35 * baseline.loc[region, "persistence_mae"])
        np.testing.assert_allclose(delta.sum(), group.test_delta.mean(), atol=1e-9)
        for i, date in enumerate(regional.target_end_date):
            rows.append(
                dict(
                    region=region,
                    tree_id=tid,
                    mode=mode,
                    policy=policy,
                    date=date,
                    lag_days=lag[i],
                    peak_offset=i - peak,
                    contribution_pp=delta[i],
                )
            )
    return pd.DataFrame(rows)


def diagnostics(manifest):
    ids = sorted(manifest["orders"])
    frames = {}
    for name in (
        "pairs",
        "structure",
        "controls",
        "depth",
        "futs",
        "decisions",
        "end5",
        "orders",
        "windows",
        "curves",
        "caps",
    ):
        frames[name] = pd.concat(
            [
                pd.read_csv(WORK / f"{name}-{tid}.csv", float_precision="round_trip")
                for tid in ids
            ],
            ignore_index=True,
        )
    require(
        len(frames["pairs"]) == 209
        and len(frames["controls"]) == 108
        and len(frames["futs"]) == 378,
        "mechanism coverage",
    )
    require(
        len(frames["orders"]) == 9 * 407 * 21
        and len(frames["windows"]) == 9 * 3 * 21 * 32,
        "order/window coverage",
    )
    require(
        len(frames["caps"]) == 9 * 3 * 7 * 3
        and len(frames["curves"]) == 9 * 3 * 7 * 21,
        "resource coverage",
    )
    frames["decisions"] = pd.concat(
        [frames["decisions"], frames.pop("end5")], ignore_index=True
    )
    decisions = frames["decisions"]
    counts = decisions.groupby(
        ["tree_id", "origin", "continuation", "horizon"]
    ).states.sum()
    require(len(counts) == 9 * 3 * 2 * 6, "decision states")
    for (_, origin, _, horizon), count in counts.items():
        steps = {"end5": 4, "1": 19, "3": 17, "5": 15, "10": 9, "20": 19}[str(horizon)]
        require(
            count == steps * 200 * (100 if origin == "random" else 1), "state count"
        )
    raw = frames["orders"]
    by_order = (
        raw.groupby(["region", "tree_id", "variant", "policy", "budget"])
        .gain.agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    frames["order_effects"] = by_order
    frames["first_branch"] = (
        raw.groupby(
            ["region", "tree_id", "variant", "first_branch", "policy", "budget"]
        )
        .gain.agg(["mean", "size"])
        .reset_index()
    )
    frames.pop("orders")
    costs = frames["curves"]
    # BG-MCTS has distinct trajectories for each planned budget.
    main = costs[
        (costs["mode"] == "main")
        & costs.step.isin([5, 10, 20])
        & ((costs.policy != "bg_mcts") | (costs.step == 20))
    ]
    check = main.merge(
        pd.read_csv(SERIES / "tree_summary.csv"),
        left_on=["tree_id", "policy", "step"],
        right_on=["tree_id", "policy", "budget"],
        validate="1:1",
    )
    require(len(check) == 171, "costs")
    for a, b in (
        ("gain", "improvement_pct"),
        ("requests", "total_requests"),
        ("input_tokens", "total_known_input_tokens"),
        ("output_tokens", "total_known_output_tokens"),
    ):
        np.testing.assert_allclose(check[a], check[b], atol=1e-9, rtol=0)
    depth = frames["depth"]
    check = depth[depth.policy.isin(["greedy", "futs", "bg_mcts"])].merge(
        by_order[by_order.variant == "both"], on=GROUP, validate="1:1"
    )
    np.testing.assert_allclose(check.gain, check["mean"], atol=1e-9, rtol=0)
    controls = frames["controls"].merge(
        depth[GROUP + ["gain"]], on=GROUP, suffixes=("_control", "_original")
    )
    controls["difference"] = controls.gain_original - controls.gain_control
    frames["controls"] = controls
    parent = frames["pairs"].copy()
    parent["gain_difference"] = parent.better_gain - parent.worse_gain
    parent["prob_difference"] = parent.better_prob - parent.worse_prob
    parent = parent.groupby(["region", "tree_id"])[
        ["gain_difference", "prob_difference"]
    ].mean()
    val = by_order[by_order.variant == "both"].pivot(
        index=["region", "tree_id", "budget"], columns="policy", values="mean"
    )
    val["greedy_minus_random"] = val.greedy - val.random
    val["greedy_minus_futs"] = val.greedy - val.futs
    frames["h1"] = (
        val[["greedy_minus_random", "greedy_minus_futs"]].join(parent).reset_index()
    )
    frames["h1"]["gain_difference_pp"] = frames["h1"].pop("gain_difference")
    frames["h1"]["prob_difference_pp"] = 100 * frames["h1"].pop("prob_difference")
    return frames


def plots(frames, output):
    from matplotlib import pyplot as plt
    from nir_stage4.plots import COLORS, LABELS, save

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained", sharey=True)
    curves = frames["curves"]
    curves = (
        curves[curves["mode"] == "shuffled"]
        .groupby(["policy", "step"])
        .mean(numeric_only=True)
    )
    for policy, label in LABELS.items():
        series = curves.loc[policy]
        for axis, x in zip(
            axes,
            (
                series.index,
                series.requests,
                (series.input_tokens + series.output_tokens) / 1000,
            ),
        ):
            axis.plot(x, series.gain, color=COLORS[policy], label=label, linewidth=1.8)
    for axis, label in zip(
        axes, ("Раскрытия", "Запросы к LLM", "Известные токены, тыс.")
    ):
        axis.set_xlabel(label)
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Снижение MAE относительно persistence, %")
    fig.suptitle("Validation 2024/25 · средние по девяти деревьям и 200 порядкам")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=7,
        frameon=False,
    )
    save(fig, output / "resources.svg")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained", sharey=True)
    overall = frames["overall"]
    for axis, mode, metric, title in zip(
        axes,
        ("shuffled", "stored", "shuffled"),
        ("validation_gain", "fallback_gain", "fallback_gain"),
        (
            "Validation · случайные порядки",
            "Test · сохранённый порядок",
            "Test · случайные порядки",
        ),
    ):
        rows = overall[overall["mode"] == mode]
        for policy, label in LABELS.items():
            subset = rows[rows.policy == policy]
            axis.plot(
                subset.budget,
                subset[metric],
                marker="o",
                color=COLORS[policy],
                label=label,
            )
        axis.axhline(0, color="grey", linewidth=0.8)
        if metric == "fallback_gain":
            axis.axhline(
                rows.ridge_gain.mean(), color="black", linestyle="--", label="Ridge"
            )
        axis.set_xticks([5, 10, 20])
        axis.set_xlabel("Раскрытия")
        axis.set_title(title)
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Снижение MAE относительно persistence, %")
    fig.legend(
        *axes[1].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=8,
        frameon=False,
    )
    save(fig, output / "transfer.svg")


def publish(output=REPORT):
    manifest = checked()
    require(
        read_json(WORK / "complete.json") == dict(programs=113, weeks=3955),
        "incomplete evaluation",
    )
    frames = diagnostics(manifest)
    frames.update(tables(manifest))
    output.mkdir(exist_ok=True, parents=True)
    for name, frame in frames.items():
        path = output / f"{name}.csv"
        if name == "extra_weeks":
            path = path.with_suffix(".csv.gz")
            frame.to_csv(path, index=False, compression=dict(method="gzip", mtime=0))
        else:
            frame.to_csv(path, index=False)
    plots(frames, output)
    manifest["control_seed"] = 882
    manifest["scripts"] = {
        str(p.relative_to(ROOT)): sha256_file(p)
        for p in sorted(Path(__file__).parent.glob("stage6*.py"))
    }
    manifest["outputs"] = {
        p.name: sha256_file(p)
        for p in sorted(output.iterdir())
        if p.suffix in {".csv", ".gz", ".svg"}
    }
    atomic_write_json(output / "manifest.json", manifest)
    print(frames["overall"].round(3).to_string(index=False))


if __name__ == "__main__":
    import argparse
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    if parser.parse_args().verify:
        with TemporaryDirectory() as path:
            output = Path(path)
            publish(output)
            for file in output.iterdir():
                require(
                    file.read_bytes() == (REPORT / file.name).read_bytes(), file.name
                )
            print("Rebuilt all outputs byte-for-byte")
    else:
        publish()
