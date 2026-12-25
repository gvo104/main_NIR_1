"""Paired child-order sensitivity checks on existing frozen trees."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import statistics
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from random import Random

from .child_order import reorder_children
from .comparison import code_provenance, trajectory_seed
from .config import ROOT, ComparisonConfig, load_config
from .metrics import budget_metrics, summarize
from .policies import DETERMINISTIC_POLICIES, make_policy
from .reporting import pressure, write_csv, write_json
from .simulator import simulate
from .tree_source import check_compatible, load_tree


def percentile(values: list[float], fraction: float) -> float:
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def aggregate_orders(summaries: list[dict]) -> list[dict]:
    """Variation is across order means, not across independent generated trees."""
    groups = {}
    for row in summaries:
        if row["scope"] == "overall":
            groups.setdefault((row["mode"], row["policy"], row["budget"]), []).append(
                row
            )
    result = []
    for (mode, policy, budget), rows in sorted(groups.items()):
        maes = [row["best_mae_mean"] for row in rows]
        result.append(
            {
                "mode": mode,
                "policy": policy,
                "budget": budget,
                "order_count": len(rows),
                "mae_mean": statistics.mean(maes),
                "mae_min": min(maes),
                "mae_p10": percentile(maes, 0.1),
                "mae_median": statistics.median(maes),
                "mae_p90": percentile(maes, 0.9),
                "mae_max": max(maes),
                **{
                    name: (
                        statistics.mean(row[name] for row in rows)
                        if all(row[name] is not None for row in rows)
                        else None
                    )
                    for name in (
                        "oracle_gap_mean",
                        "beats_baseline_mean",
                        "found_optimum_mean",
                        "error_attempts_mean",
                        "depth_pressure_mean",
                        "width_pressure_mean",
                    )
                },
            }
        )
    return result


def paired_results(summaries: list[dict]) -> list[dict]:
    groups = {}
    for row in summaries:
        if row["scope"] == "overall" and row["mode"] == "shuffled":
            groups.setdefault(row["budget"], {}).setdefault(row["order_id"], {})[
                row["policy"]
            ] = row["best_mae_mean"]
    result = []
    for budget, orders in sorted(groups.items()):
        policies = sorted(next(iter(orders.values())))
        for left, right in combinations(policies, 2):
            differences = [values[left] - values[right] for values in orders.values()]
            result.append(
                {
                    "budget": budget,
                    "left_policy": left,
                    "right_policy": right,
                    "order_count": len(differences),
                    "left_better": sum(value < -1e-9 for value in differences),
                    "equal": sum(abs(value) <= 1e-9 for value in differences),
                    "right_better": sum(value > 1e-9 for value in differences),
                    "mean_mae_difference_left_minus_right": statistics.mean(
                        differences
                    ),
                }
            )
    return result


def write_sensitivity_report(
    path: Path,
    rows: list[dict],
    pairs: list[dict],
    *,
    order_count: int,
    policy_seeds: int,
) -> None:
    labels = {
        "random": "Random",
        "epsilon_greedy": "ε-greedy",
        "exts": "ExTS",
        "ab_mcts": "AB-MCTS-A",
        "futs": "FUTS",
        "greedy": "Greedy",
        "bg_mcts": "BG-MCTS",
    }
    active = {row["policy"] for row in rows}
    stochastic = [labels[p] for p in labels if p in active - DETERMINISTIC_POLICIES]
    deterministic = [
        labels[p]
        for p in labels
        if p in active & DETERMINISTIC_POLICIES and p != "bg_mcts"
    ]
    details = []
    if stochastic:
        details.append(
            f"Для каждой из политик {', '.join(stochastic)} использованы {policy_seeds} seeds на порядок."
        )
    if deterministic:
        details.append(
            f"Для {', '.join(deterministic)} выполнено по одной траектории на порядок."
        )
    if "bg_mcts" in active:
        details.append("Для BG-MCTS каждый бюджет задаёт отдельную траекторию.")
    lines = [
        "# Чувствительность сравнения к порядку раскрытия детей",
        "",
        f"Исходный и обратный порядок плюс {order_count} случайных порядков. "
        + " ".join(details),
        "",
        "Перестановки общие для всех политик, сформированы без оценок узлов. Policy seeds одинаковы между вариантами порядка. Замороженные файлы и параметры политик не изменяются.",
        "",
        "| Порядок | Политика | Бюджет | Средний MAE | Диапазон MAE по порядкам | P(оптимум) | Давление глубины | Давление ширины |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['mode']} | {row['policy']} | {row['budget']} | {row['mae_mean']:.2f} | {row['mae_min']:.2f}–{row['mae_max']:.2f} | {row['found_optimum_mean']:.2%} | {pressure(row['depth_pressure_mean'])} | {pressure(row['width_pressure_mean'])} |"
        )
    lines.extend(
        [
            "",
            "## Greedy и FUTS на одинаковых случайных порядках",
            "",
            "| Бюджет | FUTS лучше | Равны | Greedy лучше | Среднее MAE FUTS − Greedy |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in pairs:
        if row["left_policy"] == "futs" and row["right_policy"] == "greedy":
            lines.append(
                f"| {row['budget']} | {row['left_better']} | {row['equal']} | {row['right_better']} | {row['mean_mae_difference_left_minus_right']:.2f} |"
            )
    lines.extend(
        [
            "",
            "## Границы интерпретации",
            "",
            "Диапазоны и процентили описывают изменение средних результатов по порядкам; это не доверительные интервалы и не независимые реализации LLM-деревьев. Частоты стохастических политик условны для выбранных policy seeds.",
            "",
            "Давление глубины и ширины — масса вероятности выбора недоступных узлов при снятии маски на наблюдаемом состоянии. Оно не оценивает качество отсутствующих продолжений и не доказывает превосходство другой структуры дерева.",
            "",
            "В runs.csv есть срезы по каждому seed и порядку, в order_summary.csv — агрегаты внутри порядка с равным весом деревьев, в sensitivity.csv — распределение по порядкам. Полные последовательности раскрытий и best-so-far сохранены в trajectories.jsonl.gz. Test-период и LLM API не использовались.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _saved_orders(directory, config, policy_seeds):
    """Read only complete orders from an interrupted run, including truncated gzip."""
    expected = [
        (name, "" if seed is None else str(seed), str(budget))
        for name in config.policies
        for seed in (
            (None,) if name in DETERMINISTIC_POLICIES else config.seeds[:policy_seeds]
        )
        for budget in config.budgets
    ]
    trajectories = [
        k for k in expected if k[0] == "bg_mcts" or k[2] == str(max(config.budgets))
    ]
    with (
        (directory / "runs.csv").open(newline="") as file,
        gzip.open(directory / "trajectories.jsonl.gz", "rb") as stream,
    ):
        reader = csv.DictReader(file)
        while True:
            rows = [next(reader, None) for _ in expected]
            if not rows[-1] or None in rows[-1].values():
                return
            order_id = rows[0]["order_id"]
            if any(
                row["order_id"] != order_id
                or row["tree_id"] != config.trees[0].name
                or (row["policy"], row["seed"], row["budget"]) != key
                for row, key in zip(rows, expected, strict=True)
            ):
                raise ValueError(f"{directory}: unexpected saved run")
            try:
                lines = [stream.readline() for _ in trajectories]
            except EOFError:
                return
            if not lines[-1].endswith(b"\n"):
                return
            for line, (policy, seed, budget) in zip(lines, trajectories, strict=True):
                header = json.loads(line.split(b',"events":', 1)[0] + b"}")
                if (
                    header["tree_id"] != config.trees[0].name
                    or header["order_id"] != order_id
                    or header["policy"] != policy
                    or str(header["seed"] if header["seed"] is not None else "") != seed
                    or str(header.get("planned_budget", max(config.budgets))) != budget
                ):
                    raise ValueError(f"{directory}: unexpected trajectory")
            for row in rows:
                for key, value in row.items():
                    if key not in {
                        "tree_id",
                        "order_id",
                        "mode",
                        "policy",
                        "best_node_id",
                    }:
                        row[key] = json.loads(value.lower()) if value else None
            yield order_id, rows, lines


def run_sensitivity(
    config: ComparisonConfig,
    *,
    experiment_id: str,
    random_orders: int = 200,
    policy_seeds: int = 100,
    artifact_root: Path = ROOT / "artifacts/search",
    progress=print,
    resume_from: Path | None = None,
) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", experiment_id):
        raise ValueError("unsafe experiment ID")
    if any(
        isinstance(n, bool) or not isinstance(n, int) or n <= 0
        for n in (random_orders, policy_seeds)
    ):
        raise ValueError("order and policy seed counts must be positive integers")
    if policy_seeds > len(config.seeds):
        raise ValueError("not enough policy seeds in configuration")
    destination = artifact_root / experiment_id
    if destination.exists():
        raise FileExistsError(f"experiment already exists: {destination}")
    trees = tuple(load_tree(path) for path in config.trees)
    check_compatible(trees)
    variants = [("stored", None), ("reverse", None)] + [
        ("shuffled", seed) for seed in range(random_orders)
    ]
    settings = {
        "config": config.resolved(),
        "random_orders": random_orders,
        "policy_seeds_used": list(config.seeds[:policy_seeds]),
    }
    manifest = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "status": "RUNNING",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "settings": settings,
        "code": code_provenance(),
        "trees": [
            {
                "tree_id": t.tree_id,
                "manifest_sha256": t.manifest_sha256,
                "provenance": t.provenance,
            }
            for t in trees
        ],
        "protocol": {
            "permutation": "sha256-json-child-order-v1-tree-parent-seed",
            "paired_policy_rng": "sha256-json-array-tree-policy-seed-v1; independent of order",
            "aggregation": "seeds within tree; equal tree weights; equal order weights",
            "root_visits": 0,
            "child_order_only": True,
        },
    }
    saved = iter(())
    if resume_from is not None:
        from nir_stage2.tree import read_json

        previous = read_json(resume_from / "manifest.json")
        if (
            len(trees) != 1
            or previous["status"] != "RUNNING"
            or previous["settings"] != settings
            or previous["trees"] != manifest["trees"]
            or previous["protocol"] != manifest["protocol"]
        ):
            raise ValueError("Incompatible interrupted run")
        manifest["resumed_from"] = previous["experiment_id"]
        saved = _saved_orders(resume_from, config, policy_seeds)
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / "manifest.json", manifest)
    all_summaries, all_orders = [], []
    count = 0
    try:
        # mtime=0 keeps compression deterministic; compact events omit visit snapshots
        # but preserve the exact reveal path, results and boundary diagnostic per step.
        with (
            (destination / "trajectories.jsonl.gz").open("wb") as raw,
            gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as trajectories,
            (destination / "runs.csv").open(
                "w", encoding="utf-8", newline=""
            ) as runs_file,
        ):
            writer = None
            for mode, order_seed in variants:
                order_id = mode if order_seed is None else f"shuffled-{order_seed:04d}"
                rows = []
                restored = next(saved, None)
                for tree in trees:
                    source = reorder_children(tree, mode=mode, seed=order_seed)
                    children = {
                        nid: list(n.children)
                        for nid, n in source.nodes.items()
                        if n.children
                    }
                    encoded = json.dumps(
                        children, sort_keys=True, separators=(",", ":")
                    ).encode()
                    all_orders.append(
                        {
                            "tree_id": tree.tree_id,
                            "order_id": order_id,
                            "children": children,
                            "sha256": hashlib.sha256(encoded).hexdigest(),
                        }
                    )
                    if restored is not None:
                        saved_id, rows, lines = restored
                        if saved_id != order_id:
                            raise ValueError("Interrupted run has a missing order")
                        if writer is None:
                            writer = csv.DictWriter(runs_file, fieldnames=list(rows[0]))
                            writer.writeheader()
                        writer.writerows(rows)
                        trajectories.writelines(lines)
                        count += len(lines)
                        manifest["restored_orders"] = (
                            manifest.get("restored_orders", 0) + 1
                        )
                        continue
                    for name in config.policies:
                        seeds = (
                            (None,)
                            if name in DETERMINISTIC_POLICIES
                            else config.seeds[:policy_seeds]
                        )
                        for seed in seeds:
                            derived = trajectory_seed(tree.tree_id, name, seed)
                            for run_budget in (
                                config.budgets
                                if name == "bg_mcts"
                                else (max(config.budgets),)
                            ):
                                result = simulate(
                                    source,
                                    make_policy(
                                        name,
                                        epsilon=config.epsilon,
                                        c_puct=config.c_puct,
                                        adaptive=config.adaptive,
                                    ),
                                    budget=run_budget,
                                    rng=Random(derived),
                                )
                                identity = {
                                    "tree_id": tree.tree_id,
                                    "order_id": order_id,
                                    "mode": mode,
                                    "order_seed": order_seed,
                                    "policy": name,
                                    "seed": seed,
                                }
                                if name == "bg_mcts":
                                    identity["planned_budget"] = run_budget
                                compact_events = [
                                    {
                                        k: v
                                        for k, v in e.items()
                                        if k not in {"visits", "revealed_children"}
                                    }
                                    for e in result["events"]
                                ]
                                trajectories.write(
                                    (
                                        json.dumps(
                                            {
                                                **identity,
                                                "derived_seed": derived,
                                                **result,
                                                "events": compact_events,
                                            },
                                            allow_nan=False,
                                            separators=(",", ":"),
                                        )
                                        + "\n"
                                    ).encode()
                                )
                                count += 1
                                for budget in (
                                    (run_budget,)
                                    if name == "bg_mcts"
                                    else config.budgets
                                ):
                                    row = {
                                        **{
                                            k: v
                                            for k, v in identity.items()
                                            if k != "planned_budget"
                                        },
                                        **budget_metrics(
                                            result,
                                            budget,
                                            baseline_mae=source.nodes[
                                                source.root_id
                                            ].mae,
                                            oracle_mae=source.oracle_mae,
                                        ),
                                    }
                                    if writer is None:
                                        writer = csv.DictWriter(
                                            runs_file, fieldnames=list(row)
                                        )
                                        writer.writeheader()
                                    writer.writerow(row)
                                    rows.append(row)
                all_summaries.extend(
                    {"order_id": order_id, "mode": mode, "order_seed": order_seed, **r}
                    for r in summarize(rows)
                )
                if mode != "shuffled" or (order_seed + 1) % 20 == 0:
                    progress(f"{order_id}: completed; {count} trajectories")
        write_json(destination / "orders.json", {"orders": all_orders})
        write_csv(destination / "order_summary.csv", all_summaries)
        aggregate, pairs = aggregate_orders(all_summaries), paired_results(
            all_summaries
        )
        write_csv(destination / "sensitivity.csv", aggregate)
        if pairs:
            write_csv(destination / "paired.csv", pairs)
        write_sensitivity_report(
            destination / "report.md",
            aggregate,
            pairs,
            order_count=random_orders,
            policy_seeds=policy_seeds,
        )
        manifest.update(status="COMPLETE", trajectory_count=count)
        manifest["outputs"] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in destination.iterdir()
            if p.name != "manifest.json"
        }
    except Exception as exc:
        manifest.update(status="FAILED", error_type=type(exc).__name__)
        raise
    finally:
        write_json(destination / "manifest.json", manifest)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/search.toml")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--random-orders", type=int, default=200)
    parser.add_argument("--policy-seeds", type=int, default=100)
    args = parser.parse_args()
    try:
        destination = run_sensitivity(
            load_config(args.config),
            experiment_id=args.experiment_id,
            random_orders=args.random_orders,
            policy_seeds=args.policy_seeds,
        )
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Sensitivity check failed: {exc}\n")
    print(json.dumps({"experiment": str(destination), "status": "COMPLETE"}))


if __name__ == "__main__":
    main()
